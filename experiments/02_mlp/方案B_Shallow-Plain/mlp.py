"""路线 02 / 方案 B「Shallow-Plain」网络本体：Affine → ReLU → Inverted Dropout ×2 → Affine(10) → Softmax+CE。

方案来源：`refs/expert_reports/02_mlp_solutions.md` → 方案 B（§4.1 结构表、§4.2 反向传播推导、
§2.5 优化器/初始化/调度、§2.6 公共实现蓝图）。

结构（文档 §4.1 原样，L0 落地，禁止夹带私改）：
    Input (N,784)
     → Affine(512) → ReLU → Inverted Dropout(keep_p=0.90)
     → Affine(256) → ReLU → Inverted Dropout(keep_p=0.90)
     → Affine(10)  → Softmax + Cross-Entropy
可训练参数 535,818（约 53.6 万），无 BN，无增强，无 PCA。

合规（§4.11）：前向、Softmax-CE、逐层梯度、Inverted Dropout 反向、Adam/Momentum 更新
全部手推 + NumPy 实现；无自动微分、无现成层、无库优化器；仅依赖 numpy。
"""

import numpy as np

# --------------------------------------------------------------------------
# 初始化（§2.5 初始化表）
# --------------------------------------------------------------------------
def init_params(layer_dims, rng, dtype=np.float32):
    """layer_dims 例：[784, 512, 256, 10]。He 初始化 std=sqrt(2/fan_in)，偏置全零。"""
    params = {}
    for l in range(1, len(layer_dims)):
        fan_in, fan_out = layer_dims[l - 1], layer_dims[l]
        std = np.sqrt(2.0 / fan_in)  # He et al. 2015（ReLU）
        params[f"W{l}"] = (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)
        params[f"b{l}"] = np.zeros(fan_out, dtype=dtype)
    return params


# --------------------------------------------------------------------------
# 前向（§4.2 前向式）
# --------------------------------------------------------------------------
def forward(X, params, training=True, rng=None, keep_p=(0.90, 0.90), masks=None):
    """X: (N,784) float32 → (logits, cache)。

    training=False 时**不创建 mask**（§4.10 风险①：推理仍在用 dropout 是本方案头号 bug）。
    keep_p 是**保留率**（不是丢弃率）——变量命名统一 keep_p 以防 p=0.1 被当成保留 10%（风险③）。

    masks=(M1, M2)：梯度校验专用。数值差分要求 L(θ+h) 与 L(θ-h) 经历**同一随机路径**
    （§2.9「随机性」条目），传入缓存的 mask 可让差分两侧复用同一 mask，同时仍走产品代码。
    """
    p1, p2 = keep_p
    cache = {"X": X, "training": training, "keep_p": keep_p}

    Z1 = X @ params["W1"] + params["b1"]
    H1 = np.maximum(Z1, 0.0)
    cache.update(Z1=Z1, H1=H1)
    if training:
        if masks is not None:
            M1 = masks[0]
        else:
            M1 = (rng.random(H1.shape) < p1).astype(np.float32) / p1  # inverted：训练期放大 1/p
        A1 = H1 * M1
        cache["M1"] = M1
    else:
        A1 = H1

    Z2 = A1 @ params["W2"] + params["b2"]
    H2 = np.maximum(Z2, 0.0)
    cache.update(A1=A1, Z2=Z2, H2=H2)
    if training:
        if masks is not None:
            M2 = masks[1]
        else:
            M2 = (rng.random(H2.shape) < p2).astype(np.float32) / p2
        A2 = H2 * M2
        cache["M2"] = M2
    else:
        A2 = H2

    logits = A2 @ params["W3"] + params["b3"]
    cache.update(A2=A2, logits=logits)
    return logits, cache


# --------------------------------------------------------------------------
# 损失：数值稳定 Softmax + CE（§2.3）+ L2（§2.5：L2 写在损失里）
# --------------------------------------------------------------------------
def softmax_cross_entropy(logits, y, l2=0.0, params=None):
    """返回 (total_loss, dlogits)。dlogits = (P - Y)/N。

    必须先做 log-sum-exp 再算 loss，不能先算概率再 log（文档 §2.3 明确要求）。
    """
    n = logits.shape[0]
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    lse = m + np.log(e.sum(axis=1, keepdims=True))          # (N,1)
    correct = logits[np.arange(n), y].reshape(-1, 1)
    data_loss = float(np.mean(lse - correct))

    P = e / e.sum(axis=1, keepdims=True)
    dlogits = P.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n                                            # Δ3 = (P-Y)/N

    total = data_loss
    if l2 and params is not None:
        total += 0.5 * l2 * sum(float(np.sum(v * v)) for k, v in params.items() if k.startswith("W"))
    return total, dlogits


# --------------------------------------------------------------------------
# 反向（§4.2 逐层式；顺序 输出Affine3 → Dropout2 → ReLU2 → Affine2 → Dropout1 → ReLU1 → Affine1）
# --------------------------------------------------------------------------
def backward(dlogits, cache, params, l2=0.0):
    """返回 grads（键与可学习 params 一一对应）。L2 只作用于 W。"""
    X = cache["X"]
    n = X.shape[0]
    grads = {}

    # 输出层 Affine3
    A2 = cache["A2"]
    d3 = dlogits
    grads["W3"] = A2.T @ d3
    grads["b3"] = d3.sum(axis=0)
    G_A2 = d3 @ params["W3"].T

    # Dropout2 → ReLU2 → Affine2
    if cache["training"]:
        G_H2 = G_A2 * cache["M2"]                            # mask 已含 1/p，反向复用同一 mask
    else:
        G_H2 = G_A2
    d2 = G_H2 * (cache["Z2"] > 0)
    grads["W2"] = cache["A1"].T @ d2
    grads["b2"] = d2.sum(axis=0)
    G_A1 = d2 @ params["W2"].T

    # Dropout1 → ReLU1 → Affine1
    if cache["training"]:
        G_H1 = G_A1 * cache["M1"]
    else:
        G_H1 = G_A1
    d1 = G_H1 * (cache["Z1"] > 0)
    grads["W1"] = X.T @ d1
    grads["b1"] = d1.sum(axis=0)

    if l2:
        for k in ("W1", "W2", "W3"):
            grads[k] = grads[k] + l2 * params[k]             # 与 0.5·λ·||W||² 对应
    return grads


# --------------------------------------------------------------------------
# 优化器（§2.5：自实现 Adam / Momentum，bias correction 必须做）
# --------------------------------------------------------------------------
def init_opt_state(params):
    state = {"t": 0}
    for k, v in params.items():
        state[f"m_{k}"] = np.zeros_like(v)
        state[f"v_{k}"] = np.zeros_like(v)
    return state


def optimizer_step(params, grads, state, lr, kind="adam", beta1=0.9, beta2=0.999, eps=1e-8, mu=0.9):
    """原地更新 params 与 state。t 从 1 开始计数。"""
    state["t"] += 1
    t = state["t"]
    for k in params:
        g = grads[k]
        assert g.shape == params[k].shape, f"{k} 梯度形状 {g.shape} != {params[k].shape}"
        if kind == "adam":
            m = state[f"m_{k}"]
            v = state[f"v_{k}"]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            mhat = m / (1.0 - beta1 ** t)
            vhat = v / (1.0 - beta2 ** t)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        elif kind == "momentum":
            v = state[f"v_{k}"]
            v *= mu
            v += g
            params[k] -= lr * v
        else:
            raise ValueError(kind)


# --------------------------------------------------------------------------
# 学习率调度（§2.5 余弦退火）
# --------------------------------------------------------------------------
def cosine_lr(epoch, eta0, eta_min, total_epochs):
    """eta_e = eta_min + 0.5*(eta0-eta_min)*(1+cos(pi*e/E))"""
    return eta_min + 0.5 * (eta0 - eta_min) * (1.0 + np.cos(np.pi * epoch / total_epochs))


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def evaluate(params, X, y, batch_size=4096, l2=0.0):
    """training=False 分批评估（文档 §2.6 骨架：每 epoch 以 training=False 评估）。

    返回 dict(val_data_loss, val_total_loss, val_acc, val_err).
    """
    n = len(y)
    correct = 0
    data_loss_sum = 0.0
    for s in range(0, n, batch_size):
        Xb, yb = X[s:s + batch_size], y[s:s + batch_size]
        logits, _ = forward(Xb, params, training=False)
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        lse = m + np.log(e.sum(axis=1, keepdims=True))
        data_loss_sum += float(np.sum(lse.ravel() - logits[np.arange(len(yb)), yb]))
        correct += int(np.sum(logits.argmax(axis=1) == yb))
    data_loss = data_loss_sum / n
    total = data_loss
    if l2:
        total += 0.5 * l2 * sum(float(np.sum(v * v)) for k, v in params.items() if k.startswith("W"))
    acc = correct / n
    return dict(val_data_loss=data_loss, val_total_loss=total, val_acc=acc, val_err=1.0 - acc)


def predict_batch(params, X, batch_size=4096):
    out = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), batch_size):
        logits, _ = forward(X[s:s + batch_size], params, training=False)
        out[s:s + batch_size] = logits.argmax(axis=1)
    return out


def grad_global_norm(grads):
    return float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
