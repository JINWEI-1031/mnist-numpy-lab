"""路线 03 / 方案 B「Ciresan-MC」网络本体 —— 文档 §4.1 架构 + §4.2 三处差异。

**B 尺寸（文档 §4.1「形状自洽」表，默认）**
    (N,1,32,32)                                  # 28×28 **已在数据侧 pad 2**
     → Conv1 20@5x5 p=0 → BN1 → ReLU → MaxPool2  → (N,20,14,14)
     → Conv2 40@5x5 p=2 → BN2 → ReLU → MaxPool2  → (N,40,7,7)
     → Flatten(1960) → FC150 → ReLU → Dropout(p_drop=0.5) → FC10 → Softmax+CE

**Bs 尺寸（文档 §4.8 降级开关：通道 20/40 → 16/32）**，其余不变。

可训练参数量（B）：520 + 40 + 20,040 + 80 + 294,150 + 1,510 = **316,340**（文档 §4.1 同值）。
另有 BN running_mean/running_var 共 120 个 —— **不是可学习参数**，但必须与权重一起序列化。

与方案 A（`../方案A_Modern-LeNet/cnn.py`）的三处差异（文档 §4.2）：
  1. 卷积核 **5×5**（A 是 3×3）⇒ im2col 内存放大 **25×**（A 是 9×）；
     `dW = dỸᵀ X̃`、`dX = col2im(dỸ W̃)` 的公式一字不改。
  2. **输入 padding 放在数据侧**（第 0 层 pad 2，见 `preprocess.Preprocessor(pad=2)`），
     conv1 的 `pad=0`；conv2 仍需 `pad=2`（same）。
  3. Dropout **p=0.5**（A 是 0.3）：宽 FC5（29.4 万参数，占 93%）需要更强的 dropout。

合规：前向、全部逐层梯度、优化器更新均手推 + NumPy 实现；无自动微分 / 现成层 / 库优化器。
"""

import numpy as np

from layers import (BN_EPS, BN_MOMENTUM, bn2d_backward, bn2d_forward, conv_backward,
                    conv_forward, dropout_backward, fc_backward, fc_forward,
                    im2col_indices, maxpool_backward, maxpool_forward, relu_backward)
from optim import learnable_keys

# 文档 §4.1：conv 核 5×5；conv1 无 pad（pad 已在输入上做），conv2 pad=2（same）
K = 5
CONV1_PAD = 0
CONV2_PAD = 2

PRESETS = {
    # 文档 §4.1 标准尺寸：20C5 / 40C5 + FC150 + dropout 0.5（保留率 0.5）
    "B": dict(c1=20, c2=40, hidden=150, keep_p=0.5),
    # 文档 §4.8 降级档：通道 16/32，其余（含 FC150、dropout 0.5）不变
    "Bs": dict(c1=16, c2=32, hidden=150, keep_p=0.5),
}


# --------------------------------------------------------------------------
# 参数初始化（He，与方案 A 同式，只把 d_in 换成 C·25）
# --------------------------------------------------------------------------
def init_params(variant="B", rng=None, dtype=np.float32, n_channels=1):
    """He 初始化：W ~ N(0, sqrt(2/d_in))，d_in = C·k_h·k_w；bias=0；γ=1, β=0。

    W 形状约定：卷积 (F,C,kh,kw)（与 `layers.conv_forward` 一致），全连接 (d_in,d_out)。
    running_mean=0, running_var=1。
    """
    cfg = PRESETS[variant]
    c1, c2 = cfg["c1"], cfg["c2"]
    params = {}

    for i, (c_in, out_ch) in enumerate(((n_channels, c1), (c1, c2)), start=1):
        std = np.sqrt(2.0 / (c_in * K * K))
        params[f"conv{i}_W"] = (rng.standard_normal((out_ch, c_in, K, K)) * std).astype(dtype)
        params[f"conv{i}_b"] = np.zeros(out_ch, dtype=dtype)
        params[f"gamma{i}"] = np.ones(out_ch, dtype=dtype)
        params[f"beta{i}"] = np.zeros(out_ch, dtype=dtype)
        params[f"running_mean{i}"] = np.zeros(out_ch, dtype=dtype)
        params[f"running_var{i}"] = np.ones(out_ch, dtype=dtype)

    flat_dim = c2 * 7 * 7
    if cfg["hidden"]:
        params["fc1_W"] = (rng.standard_normal((flat_dim, cfg["hidden"]))
                           * np.sqrt(2.0 / flat_dim)).astype(dtype)
        params["fc1_b"] = np.zeros(cfg["hidden"], dtype=dtype)
        in_dim = cfg["hidden"]
    else:
        in_dim = flat_dim
    params["fc2_W"] = (rng.standard_normal((in_dim, 10)) * np.sqrt(2.0 / in_dim)).astype(dtype)
    params["fc2_b"] = np.zeros(10, dtype=dtype)
    return params


def count_params(params):
    learnable = int(sum(params[k].size for k in learnable_keys(params)))
    running = int(sum(params[k].size for k in params if k.startswith("running_")))
    return learnable, running


def build_indices(variant="B", H=32, W=32, n_channels=1):
    """预计算两层的 im2col 索引表（§6.6 优化第 1 条：只依赖形状，不依赖数据）。

    形状流（文档 §4.1）：
        (32,32) --conv1 k5 p0--> (28,28) --MP2--> (14,14)
        (14,14) --conv2 k5 p2--> (14,14) --MP2--> (7,7)
    """
    cfg = PRESETS[variant]
    h1, w1 = H - (K - 1), W - (K - 1)                 # conv1 k5 p0 ⇒ 28×28
    p1h, p1w = h1 // 2, w1 // 2                       # MaxPool2 ⇒ 14×14
    i1 = im2col_indices(n_channels, H, W, K, K, stride=1, pad=CONV1_PAD)
    i2 = im2col_indices(cfg["c1"], p1h, p1w, K, K, stride=1, pad=CONV2_PAD)
    return (i1, i2)


# --------------------------------------------------------------------------
# 前向（§4.1 层序）
# --------------------------------------------------------------------------
def forward(X, params, training=True, rng=None, keep_p=0.5, masks=None,
            update_running=None, indices=None, variant="B", eps=BN_EPS,
            momentum=BN_MOMENTUM):
    """X: (N,1,32,32) NCHW → (logits (N,10), cache)。

    - training=False 时：BN 走 running 统计、Dropout 恒等（**不采样 mask**）。
    - update_running=None 时沿用 training；梯度校验必须显式传 False（§7.3 坑 2：
      差分两次前向不得改写 running 统计）。
    - masks={"dropout": M} 让校验两侧走同一随机路径。
    """
    if update_running is None:
        update_running = training
    cfg = PRESETS[variant]
    idx1, idx2 = indices if indices is not None else (None, None)
    cache = {"training": training, "keep_p": keep_p, "variant": variant}

    # Conv1 20@5x5 p0 → BN1 → ReLU → Pool1      (N,1,32,32) → (N,20,14,14)
    Z1, c_conv1 = conv_forward(X, params["conv1_W"], params["conv1_b"], 1, CONV1_PAD, idx1)
    V1, c_bn1 = bn2d_forward(Z1, params["gamma1"], params["beta1"],
                             params["running_mean1"], params["running_var1"],
                             training, update_running, eps, momentum)
    P1, c_pool1 = maxpool_forward(np.maximum(V1, 0.0), 2, 2, 2)

    # Conv2 40@5x5 p2 → BN2 → ReLU → Pool2      (N,20,14,14) → (N,40,7,7)
    Z2, c_conv2 = conv_forward(P1, params["conv2_W"], params["conv2_b"], 1, CONV2_PAD, idx2)
    V2, c_bn2 = bn2d_forward(Z2, params["gamma2"], params["beta2"],
                             params["running_mean2"], params["running_var2"],
                             training, update_running, eps, momentum)
    P2, c_pool2 = maxpool_forward(np.maximum(V2, 0.0), 2, 2, 2)

    # Flatten（§1.2 C-order，1960）→ FC150 → ReLU → Dropout → FC10
    F0 = P2.reshape(P2.shape[0], -1)
    D1 = H1 = M = fc1_cache = None
    if cfg["hidden"]:
        H1, fc1_cache = fc_forward(F0, params["fc1_W"], params["fc1_b"])
        H1r = np.maximum(H1, 0.0)
        if training and keep_p < 1.0:
            M = masks["dropout"] if (masks is not None and "dropout" in masks) else \
                (rng.random(H1r.shape) < keep_p).astype(H1r.dtype) / keep_p
            D1 = H1r * M
        else:
            D1 = H1r
    else:
        D1 = F0
    logits, fc2_cache = fc_forward(D1, params["fc2_W"], params["fc2_b"])

    cache.update(conv1=c_conv1, bn1=c_bn1, V1=V1, pool1=c_pool1,
                 conv2=c_conv2, bn2=c_bn2, V2=V2, pool2=c_pool2,
                 P2_shape=P2.shape, F0=F0, H1=H1, mask=M, fc1=fc1_cache, fc2=fc2_cache)
    return logits, cache


# --------------------------------------------------------------------------
# 反向（§4.2：与方案 A 逐字复用，只换核尺寸与 dropout 强度）
# --------------------------------------------------------------------------
def backward(dlogits, cache, params):
    """返回 grads，键与**可学习** params 一一对应（不含 running_*）。"""
    grads = {}

    # 输出层 FC2（§3.2 b）
    G, grads["fc2_W"], grads["fc2_b"] = fc_backward(dlogits, cache["fc2"])
    if cache["H1"] is not None:
        G = dropout_backward(G, cache["mask"], cache["keep_p"])  # (c)
        G = relu_backward(G, cache["H1"])                        # (d)
        G, grads["fc1_W"], grads["fc1_b"] = fc_backward(G, cache["fc1"])  # (b)

    # Flatten 的伴随 = reshape 回 Pool2 输出形状
    G = G.reshape(cache["P2_shape"])
    G = maxpool_backward(G, cache["pool2"])                      # (e)
    G = relu_backward(G, cache["V2"])                            # (d)
    G, grads["gamma2"], grads["beta2"] = bn2d_backward(G, cache["bn2"])   # (g)
    G, grads["conv2_W"], grads["conv2_b"] = conv_backward(G, cache["conv2"])  # (f)
    G = maxpool_backward(G, cache["pool1"])                      # (e)
    G = relu_backward(G, cache["V1"])                            # (d)
    G, grads["gamma1"], grads["beta1"] = bn2d_backward(G, cache["bn1"])   # (g)
    G, grads["conv1_W"], grads["conv1_b"] = conv_backward(G, cache["conv1"])  # (f)
    grads["dX"] = G                                              # 输入梯度（通常不用，留作调试）
    return grads


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def evaluate(params, X, y, batch_size=1024, variant="B", indices=None):
    """training=False 分批评估（BN 走冻结的 running 统计）。"""
    n = len(y)
    correct = 0
    loss_sum = 0.0
    for s in range(0, n, batch_size):
        Xb, yb = X[s:s + batch_size], y[s:s + batch_size]
        logits, _ = forward(Xb, params, training=False, indices=indices, variant=variant)
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        lse = m + np.log(e.sum(axis=1, keepdims=True))
        loss_sum += float(np.sum(lse.ravel() - logits[np.arange(len(yb)), yb]))
        correct += int(np.sum(logits.argmax(axis=1) == yb))
    acc = correct / n
    return dict(val_loss=loss_sum / n, val_acc=acc, val_err=1.0 - acc)


def predict_batch(params, X, batch_size=1024, variant="B", indices=None):
    out = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), batch_size):
        logits, _ = forward(X[s:s + batch_size], params, training=False,
                            indices=indices, variant=variant)
        out[s:s + batch_size] = logits.argmax(axis=1)
    return out
