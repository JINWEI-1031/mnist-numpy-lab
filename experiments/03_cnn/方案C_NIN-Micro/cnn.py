"""路线 03 / 方案 C「NIN-Micro」网络本体 —— 文档 §5.1 架构表 + §5.2 反向。

**全卷积，无全连接层**（这是本方案与 A / B 最本质的差别）：

    (N,1,28,28)
     ─ Block 1 ─
     1a Conv 3×3 p=1  1→32   → 1b BN+ReLU
     1c Conv 1×1      32→32  → 1d BN+ReLU
     1e Conv 1×1      32→32  → 1f BN+ReLU
     2  MaxPool 2×2 s2        → (N,32,14,14)
     3  Dropout2d p=0.2（逐通道）
     ─ Block 2 ─
     4a Conv 3×3 p=1  32→64  → 4b BN+ReLU
     4c Conv 1×1      64→64  → 4d BN+ReLU
     4e Conv 1×1      64→64  → 4f BN+ReLU
     5  MaxPool 2×2 s2        → (N,64,7,7)
     6  Dropout2d p=0.2
     ─ 分类头（无 FC） ─
     7a Conv 1×1      64→10  → (N,10,7,7)   7b BN（可选，默认关）
     8  Global Average Pool   → (N,10)  ← 直接当 logits 送 Softmax+CE

**mlpconv 的含义**（§5.1 来源 #5, arXiv:1312.4400）：`1 个 3×3 + 2 个 1×1` 构成一个"微网络"，
在每个像素位置上对通道做非线性混合；GAP 让 10 个通道与 10 个类别一一对应。

参数量：文档 §5.1 逐层表之和 = **30,474**（文档末行写 30,434，差 40，见 gradcheck 的核对输出）；
running 统计 576 个（6 个 BN × 2 × 通道数）—— 不是可学习参数，但必须随权重序列化
（文档 §3.8 风险①：漏了推理期会掉 5–20%）。

合规：前向、全部逐层梯度、Adam 更新均手推 + NumPy 实现；无自动微分 / 现成层 / 库优化器。
"""

import numpy as np

from layers import (BN_EPS, BN_MOMENTUM, bn2d_backward, bn2d_forward, conv1x1_backward,
                    conv1x1_forward, conv_backward, conv_forward, dropout2d_backward,
                    dropout2d_forward, gap_backward, gap_forward, im2col_indices,
                    maxpool_backward, maxpool_forward, relu_backward)
from optim import learnable_keys

PRESETS = {
    # 文档 §5.1 架构表（L0 默认）：通道 32 / 64
    "M": dict(c1=32, c2=64, keep_p=0.8),        # Dropout2d p=0.2 ⇒ 保留率 0.8
    # 文档 §5.6 搜索范围里的下档 24/48：仅供冒烟 / 降级用，非 L0
    "S": dict(c1=24, c2=48, keep_p=0.8),
}


# --------------------------------------------------------------------------
# 参数初始化（§5.6 初始化行：He；γ=1, β=0）
# --------------------------------------------------------------------------
def init_params(variant="M", rng=None, dtype=np.float32, n_channels=1, head_bn=False):
    """He 初始化：W ~ N(0, sqrt(2/d_in))，d_in = C·k_h·k_w（k=1 时 d_in = C）。

    参数命名：
      `conv{i}_W/b`  3×3 卷积（i=1,2）
      `m{i}{j}_W/b`  block i 的第 j 个 1×1 卷积（j=1,2）
      `ch_W/b`       分类头 1×1（c2 → 10）
      BN 的 γ/β 与其前面的卷积同名后缀（gamma1 / gamma1b / gamma1c ...）
    """
    cfg = PRESETS[variant]
    c1, c2 = cfg["c1"], cfg["c2"]
    p = {}

    def _bn(tag, ch):
        p[f"gamma{tag}"] = np.ones(ch, dtype=dtype)
        p[f"beta{tag}"] = np.zeros(ch, dtype=dtype)
        p[f"running_mean{tag}"] = np.zeros(ch, dtype=dtype)
        p[f"running_var{tag}"] = np.ones(ch, dtype=dtype)

    # Block 1
    p["conv1_W"] = (rng.standard_normal((c1, n_channels, 3, 3))
                    * np.sqrt(2.0 / (n_channels * 9))).astype(dtype)
    p["conv1_b"] = np.zeros(c1, dtype=dtype)
    _bn("1", c1)
    for j in (1, 2):
        p[f"m1{j}_W"] = (rng.standard_normal((c1, c1, 1, 1))
                         * np.sqrt(2.0 / c1)).astype(dtype)
        p[f"m1{j}_b"] = np.zeros(c1, dtype=dtype)
        _bn(f"1{'b' if j == 1 else 'c'}", c1)

    # Block 2
    p["conv2_W"] = (rng.standard_normal((c2, c1, 3, 3))
                    * np.sqrt(2.0 / (c1 * 9))).astype(dtype)
    p["conv2_b"] = np.zeros(c2, dtype=dtype)
    _bn("2", c2)
    for j in (1, 2):
        p[f"m2{j}_W"] = (rng.standard_normal((c2, c2, 1, 1))
                         * np.sqrt(2.0 / c2)).astype(dtype)
        p[f"m2{j}_b"] = np.zeros(c2, dtype=dtype)
        _bn(f"2{'b' if j == 1 else 'c'}", c2)

    # 分类头：GAP **之前**必须是 10 通道（§5.8 风险②）
    p["ch_W"] = (rng.standard_normal((10, c2, 1, 1)) * np.sqrt(2.0 / c2)).astype(dtype)
    p["ch_b"] = np.zeros(10, dtype=dtype)
    if head_bn:                      # 7b：可选，默认关
        _bn("H", 10)
    return p


def count_params(params):
    learnable = int(sum(params[k].size for k in learnable_keys(params)))
    running = int(sum(params[k].size for k in params if k.startswith("running_")))
    return learnable, running


def build_indices(variant="M", H=28, W=28, n_channels=1):
    """两个 3×3 卷积的 im2col 索引表（28×28 与 14×14）；1×1 走 reshape 快路径不需要索引表。"""
    cfg = PRESETS[variant]
    i1 = im2col_indices(n_channels, H, W, 3, 3, stride=1, pad=1)
    i2 = im2col_indices(cfg["c1"], H // 2, W // 2, 3, 3, stride=1, pad=1)
    return (i1, i2)


# --------------------------------------------------------------------------
# 前向（§5.1 层序）
# --------------------------------------------------------------------------
def forward(X, params, training=True, rng=None, keep_p=0.8, masks=None,
            update_running=None, indices=None, variant="M", eps=BN_EPS,
            momentum=BN_MOMENTUM):
    """X: (N,C,H,W) NCHW → (logits (N,10), cache)。

    - training=False：BN 走 running 统计、Dropout2d 恒等（**不采样 mask**）。
    - update_running=None 时沿用 training；梯度校验必须显式传 False（§7.3 坑 2）。
    - masks={"do1":…, "do2":…} 让校验两侧走同一随机路径。
    - `head_bn`：7b 是否存在由 params 里有没有 `gammaH` 自动判定。
    """
    if update_running is None:
        update_running = training
    idx1, idx2 = indices if indices is not None else (None, None)
    head_bn = "gammaH" in params
    cache = {"training": training, "keep_p": keep_p, "variant": variant}

    # ---- Block 1 ----
    Z1, c_conv1 = conv_forward(X, params["conv1_W"], params["conv1_b"], 1, 1, idx1)
    V1a, c_bn1 = bn2d_forward(Z1, params["gamma1"], params["beta1"],
                              params["running_mean1"], params["running_var1"],
                              training, update_running, eps, momentum)
    Z11, c_m11 = conv1x1_forward(np.maximum(V1a, 0.0), params["m11_W"], params["m11_b"])
    V1b, c_bn1b = bn2d_forward(Z11, params["gamma1b"], params["beta1b"],
                               params["running_mean1b"], params["running_var1b"],
                               training, update_running, eps, momentum)
    Z12, c_m12 = conv1x1_forward(np.maximum(V1b, 0.0), params["m12_W"], params["m12_b"])
    V1c, c_bn1c = bn2d_forward(Z12, params["gamma1c"], params["beta1c"],
                               params["running_mean1c"], params["running_var1c"],
                               training, update_running, eps, momentum)
    P1, c_pool1 = maxpool_forward(np.maximum(V1c, 0.0), 2, 2, 2)
    if training and keep_p < 1.0:
        M1 = masks["do1"] if (masks is not None and "do1" in masks) else None
        P1, M1 = dropout2d_forward(P1, keep_p, True, rng, M1)
    else:
        M1 = None

    # ---- Block 2 ----
    Z2, c_conv2 = conv_forward(P1, params["conv2_W"], params["conv2_b"], 1, 1, idx2)
    V2a, c_bn2 = bn2d_forward(Z2, params["gamma2"], params["beta2"],
                              params["running_mean2"], params["running_var2"],
                              training, update_running, eps, momentum)
    Z21, c_m21 = conv1x1_forward(np.maximum(V2a, 0.0), params["m21_W"], params["m21_b"])
    V2b, c_bn2b = bn2d_forward(Z21, params["gamma2b"], params["beta2b"],
                               params["running_mean2b"], params["running_var2b"],
                               training, update_running, eps, momentum)
    Z22, c_m22 = conv1x1_forward(np.maximum(V2b, 0.0), params["m22_W"], params["m22_b"])
    V2c, c_bn2c = bn2d_forward(Z22, params["gamma2c"], params["beta2c"],
                               params["running_mean2c"], params["running_var2c"],
                               training, update_running, eps, momentum)
    P2, c_pool2 = maxpool_forward(np.maximum(V2c, 0.0), 2, 2, 2)
    if training and keep_p < 1.0:
        M2 = masks["do2"] if (masks is not None and "do2" in masks) else None
        P2, M2 = dropout2d_forward(P2, keep_p, True, rng, M2)
    else:
        M2 = None

    # ---- 分类头：1×1 →（可选 BN）→ GAP → logits ----
    A, c_ch = conv1x1_forward(P2, params["ch_W"], params["ch_b"])
    assert A.shape[1] == 10, f"GAP 前必须是 10 通道（§5.8 风险②），得到 {A.shape}"
    if head_bn:
        A, c_bnH = bn2d_forward(A, params["gammaH"], params["betaH"],
                                params["running_meanH"], params["running_varH"],
                                training, update_running, eps, momentum)
    else:
        c_bnH = None
    logits, gap_shape = gap_forward(A)

    # A (N,10,7,7) 只有 ~125 KB（batch=64），缓存下来供类别置信图可视化与校验用
    cache.update(conv1=c_conv1, bn1=c_bn1, V1a=V1a, m11=c_m11, bn1b=c_bn1b, V1b=V1b,
                 m12=c_m12, bn1c=c_bn1c, V1c=V1c, pool1=c_pool1, mask1=M1,
                 conv2=c_conv2, bn2=c_bn2, V2a=V2a, m21=c_m21, bn2b=c_bn2b, V2b=V2b,
                 m22=c_m22, bn2c=c_bn2c, V2c=V2c, pool2=c_pool2, mask2=M2,
                 ch=c_ch, bnH=c_bnH, A=A, gap_shape=gap_shape)
    return logits, cache


# --------------------------------------------------------------------------
# 反向（由后往前，一层不落）
# --------------------------------------------------------------------------
def backward(dlogits, cache, params):
    """返回 grads，键与**可学习** params 一一对应（不含 running_*）。"""
    g = {}

    # GAP（§5.2(j)：均匀分配，分母 HW=49）
    G = gap_backward(dlogits, cache["gap_shape"])
    if cache["bnH"] is not None:
        G, g["gammaH"], g["betaH"] = bn2d_backward(G, cache["bnH"])
    G, g["ch_W"], g["ch_b"] = conv1x1_backward(G, cache["ch"])

    # ---- Block 2 逆序 ----
    G = dropout2d_backward(G, cache["mask2"])
    G = maxpool_backward(G, cache["pool2"])
    G = relu_backward(G, cache["V2c"])
    G, g["gamma2c"], g["beta2c"] = bn2d_backward(G, cache["bn2c"])
    G, g["m22_W"], g["m22_b"] = conv1x1_backward(G, cache["m22"])
    G = relu_backward(G, cache["V2b"])
    G, g["gamma2b"], g["beta2b"] = bn2d_backward(G, cache["bn2b"])
    G, g["m21_W"], g["m21_b"] = conv1x1_backward(G, cache["m21"])
    G = relu_backward(G, cache["V2a"])
    G, g["gamma2"], g["beta2"] = bn2d_backward(G, cache["bn2"])
    G, g["conv2_W"], g["conv2_b"] = conv_backward(G, cache["conv2"])

    # ---- Block 1 逆序 ----
    # ⚠ conv2 的输入是 **Dropout2d 之后**的 P1，故必须先过 mask1 再回 pool1。
    # （首版漏了这一步，表现为「Block2 梯度全对、Block1 全错，误差 ≈ 1/keep_p 的缩放量级」，
    #   由 Step 9 整网校验捕获 —— 分层校验各步全绿也照样能漏掉这种"少一层"的组装错误。）
    G = dropout2d_backward(G, cache["mask1"])
    G = maxpool_backward(G, cache["pool1"])
    G = relu_backward(G, cache["V1c"])
    G, g["gamma1c"], g["beta1c"] = bn2d_backward(G, cache["bn1c"])
    G, g["m12_W"], g["m12_b"] = conv1x1_backward(G, cache["m12"])
    G = relu_backward(G, cache["V1b"])
    G, g["gamma1b"], g["beta1b"] = bn2d_backward(G, cache["bn1b"])
    G, g["m11_W"], g["m11_b"] = conv1x1_backward(G, cache["m11"])
    G = relu_backward(G, cache["V1a"])
    G, g["gamma1"], g["beta1"] = bn2d_backward(G, cache["bn1"])
    G, g["conv1_W"], g["conv1_b"] = conv_backward(G, cache["conv1"])
    g["dX"] = G
    return g


# --------------------------------------------------------------------------
# 评估 / 预测 / 类别置信图（§5.3 的可视化素材）
# --------------------------------------------------------------------------
def evaluate(params, X, y, batch_size=1024, variant="M", indices=None):
    n = len(y)
    correct, loss_sum = 0, 0.0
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


def predict_batch(params, X, batch_size=1024, variant="M", indices=None):
    out = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), batch_size):
        logits, _ = forward(X[s:s + batch_size], params, training=False,
                            indices=indices, variant=variant)
        out[s:s + batch_size] = logits.argmax(axis=1)
    return out


def class_maps(params, X, variant="M", indices=None, batch_size=1024):
    """返回 GAP 之前的 (N,10,7,7) **类别置信图**（§5.3：GAP 让通道与类别一一对应）。

    只对报告里的错误分析可视化有意义（"对一张 '7'，第 7 通道的热图应该最亮"），
    不参与训练、不影响梯度。这是方案 A / B 的 FC 头做不到的可解释性。
    """
    outs = []
    for s in range(0, len(X), batch_size):
        _, cache = forward(X[s:s + batch_size], params, training=False,
                           indices=indices, variant=variant)
        outs.append(cache["A"])
    return np.concatenate(outs, axis=0)
