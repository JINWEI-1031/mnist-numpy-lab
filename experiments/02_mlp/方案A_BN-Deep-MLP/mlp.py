"""路线 02 / 方案 A「BN-Deep-MLP」网络本体：784→512→256→128→10，隐藏块 Affine→BN→ReLU。

方案来源：`refs/expert_reports/02_mlp_solutions.md`
    §3.1 逐层结构表 / §3.2 完整手写反向传播推导 / §2.4(e) BatchNorm 反向六条公式 /
    §2.5 优化器·初始化·调度 / §2.6 公共实现蓝图 / §3.9 本方案梯度校验要点

结构（文档 §3.1 原样，L0 落地，禁止夹带私改）：
    Input (N,784)
     → Affine(512) → BN → ReLU
     → Affine(256) → BN → ReLU → Inverted Dropout(keep_p=0.90)   ← 唯一一处 Dropout
     → Affine(128) → BN → ReLU
     → Affine(10)  → Softmax + Cross-Entropy

参数量（按 §3.1 结构表逐行相加）：
    W1/b1 401,920 ｜ γ1/β1 1,024 ｜ W2/b2 131,328 ｜ γ2/β2 512
    W3/b3  32,896 ｜ γ3/β3   256 ｜ W4/b4   1,290
    可训练合计 **569,226**；另有 running_mean/running_var 1,792 个 float（**不是**可学习参数）。

合规（§1.2 红线表）：前向、Softmax-CE、逐层梯度、BN 六条反向、Inverted Dropout 反向、
Adam 更新全部手推 + NumPy 实现；无自动微分、无现成层、无库优化器；仅依赖 numpy。
"""

import numpy as np

BN_EPS = 1e-5
BN_MOMENTUM = 0.9
DROPOUT_BLOCK = 2          # §3.1：Inverted Dropout 只加在第 2 个隐藏块之后
N_HIDDEN_BLOCKS = 3        # 带 BN 的隐藏块数量（Affine→BN→ReLU，l=1..3）


# --------------------------------------------------------------------------
# 可学习参数 vs 运行统计（§2.11 第 4 条：running_* 绝不进 Adam）
# --------------------------------------------------------------------------
def learnable_keys(params):
    """running_mean / running_var 走 EMA，不参与优化器（§2.6 关键要求第 5 条）。"""
    return [k for k in params
            if not (k.startswith("running_mean") or k.startswith("running_var"))]


# --------------------------------------------------------------------------
# 初始化（§2.5 初始化表）
# --------------------------------------------------------------------------
def init_params(layer_dims, rng, dtype=np.float32):
    """layer_dims = [784, 512, 256, 128, 10]。

    He 初始化 std=sqrt(2/fan_in)，偏置全零；BN: γ=1, β=0,
    running_mean=0, running_var=1（§2.5 初始化表）。
    """
    params = {}
    n_layers = len(layer_dims) - 1          # 4 个 Affine（W1..W4）
    for l in range(1, n_layers + 1):
        fan_in, fan_out = layer_dims[l - 1], layer_dims[l]
        std = np.sqrt(2.0 / fan_in)         # He et al. 2015（ReLU）
        params[f"W{l}"] = (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)
        params[f"b{l}"] = np.zeros(fan_out, dtype=dtype)
    for l in range(1, N_HIDDEN_BLOCKS + 1):
        d = layer_dims[l]                   # 隐藏块 l 的输出维度
        params[f"gamma{l}"] = np.ones(d, dtype=dtype)
        params[f"beta{l}"] = np.zeros(d, dtype=dtype)
        params[f"running_mean{l}"] = np.zeros(d, dtype=dtype)
        params[f"running_var{l}"] = np.ones(d, dtype=dtype)
    return params


# --------------------------------------------------------------------------
# BatchNorm：前向（§2.4(e)）+ 反向（六条 / 紧凑式）
# --------------------------------------------------------------------------
def bn_forward(U, gamma, beta, running_mean, running_var,
               training=True, update_running=None, eps=BN_EPS, momentum=BN_MOMENTUM):
    """对特征列归一化。返回 (V, cache)。

    training=True  → 用本批 μ/σ²，并（默认）EMA 更新 running 统计
    training=False → 用冻结的 running_mean/running_var（推理/验证/测试，§2.4(e) 路由）
    update_running=None 时取 training 的值；梯度校验须显式传 False（§3.9 第 1 条：
    两次差分前向不得改写模型状态）。
    """
    if update_running is None:
        update_running = training
    if training:
        mu = U.mean(axis=0)
        var = U.var(axis=0)                         # 总体方差（1/N），与论文一致
        if update_running:
            running_mean *= momentum
            running_mean += (1.0 - momentum) * mu
            running_var *= momentum
            running_var += (1.0 - momentum) * var
    else:
        mu = running_mean
        var = running_var
    inv = 1.0 / np.sqrt(var + eps)
    U_hat = (U - mu) * inv
    V = gamma * U_hat + beta
    return V, (U_hat, inv, mu, var, gamma)


def bn_backward(G_V, cache, eps=BN_EPS):
    """§2.4(e) 六条公式（用等价的紧凑式实现，更快且不易漏项）。

    G_V: ∂L/∂V (N,d) → (G_U, dgamma, dbeta)
    """
    U_hat, inv, mu, var, gamma = cache
    N = G_V.shape[0]
    dbeta = G_V.sum(axis=0)
    dgamma = (G_V * U_hat).sum(axis=0)
    Q = G_V * gamma                                  # ∂L/∂Û = G ⊙ γ
    sum_Q = Q.sum(axis=0)
    sum_QU = (Q * U_hat).sum(axis=0)
    G_U = (inv / N) * (N * Q - sum_Q - U_hat * sum_QU)
    return G_U, dgamma, dbeta


# --------------------------------------------------------------------------
# 前向
# --------------------------------------------------------------------------
def forward(X, params, training=True, rng=None, keep_p=0.90, masks=None,
            update_running=None, eps=BN_EPS, momentum=BN_MOMENTUM):
    """X: (N,784) → (logits, cache)。

    - training=False 时**不创建 mask**（§4.10 风险①的同款陷阱：推理仍在用 dropout 是头号 bug）
    - keep_p 是**保留率**（不是丢弃率）
    - masks=(M2,)：梯度校验专用，让 L(θ+h) 与 L(θ-h) 走**同一随机路径**（§2.9「随机性」条目）
    - update_running：见 bn_forward；BN 统计量是输入的函数不是参数，差分时会自然重算，
      但 EMA 必须暂停，否则两次损失评估会改变模型状态（§3.9 第 1 条）
    """
    cache = {"X": X, "training": training, "keep_p": keep_p}
    A = X
    for l in range(1, N_HIDDEN_BLOCKS + 1):
        U = A @ params[f"W{l}"] + params[f"b{l}"]
        V, bn_cache = bn_forward(U, params[f"gamma{l}"], params[f"beta{l}"],
                                 params[f"running_mean{l}"], params[f"running_var{l}"],
                                 training=training, update_running=update_running,
                                 eps=eps, momentum=momentum)
        H = np.maximum(V, 0.0)                       # ReLU 作用在 BN 之后的输出 V 上
        cache[f"U{l}"], cache[f"V{l}"], cache[f"H{l}"], cache[f"bn{l}"] = U, V, H, bn_cache
        cache[f"A{l-1}"] = A
        if l == DROPOUT_BLOCK and training and keep_p < 1.0:
            # keep_p=1.0 视为"Dropout 关闭"：不采样 mask，等价于恒等（§3.9 第 2 条第一步）
            if masks is not None:
                M = masks[0]
            else:
                M = (rng.random(H.shape) < keep_p).astype(H.dtype) / keep_p  # inverted：训练期放大 1/p
            A = H * M
            cache["M"] = M
        else:
            A = H
    logits = A @ params["W4"] + params["b4"]
    cache["A3"], cache["logits"] = A, logits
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
    dlogits /= n                                            # Δ4 = (P-Y)/N

    total = data_loss
    if l2 and params is not None:
        total += 0.5 * l2 * sum(float(np.sum(v * v)) for k, v in params.items() if k.startswith("W"))
    return total, dlogits


# --------------------------------------------------------------------------
# 反向（§3.2 完整反向计算图，顺序不可颠倒：ReLU → BN → Affine → Dropout）
# --------------------------------------------------------------------------
def backward(dlogits, cache, params, l2=0.0):
    """返回 grads（键与**可学习** params 一一对应）。L2 只作用于 W。"""
    X = cache["X"]
    grads = {}

    # 输出层 Affine4
    d4 = dlogits
    grads["W4"] = cache["A3"].T @ d4
    grads["b4"] = d4.sum(axis=0)
    G_A3 = d4 @ params["W4"].T

    # 隐藏块 l = 3 → 1（★ BN 在前向位于 ReLU 之前，反向必须先 ReLU 再 BN）
    G = G_A3
    for l in range(N_HIDDEN_BLOCKS, 0, -1):
        if l == DROPOUT_BLOCK and cache["training"] and "M" in cache:
            G_H = G * cache["M"]                       # mask 已含 1/p，反向复用同一 mask
        else:
            G_H = G
        G_V = G_H * (cache[f"V{l}"] > 0)               # ReLU
        G_U, grads[f"gamma{l}"], grads[f"beta{l}"] = bn_backward(G_V, cache[f"bn{l}"])
        grads[f"W{l}"] = cache[f"A{l-1}"].T @ G_U
        grads[f"b{l}"] = G_U.sum(axis=0)
        G = G_U @ params[f"W{l}"].T                    # 传到下一层（l=1 时即输入梯度，通常不用）

    if l2:
        for k in ("W1", "W2", "W3", "W4"):
            grads[k] = grads[k] + l2 * params[k]       # 与 0.5·λ·||W||² 对应
    return grads


# --------------------------------------------------------------------------
# 优化器（§2.5：自实现 Adam，bias correction 必须做）
# --------------------------------------------------------------------------
def init_opt_state(params):
    state = {"t": 0}
    for k in learnable_keys(params):
        state[f"m_{k}"] = np.zeros_like(params[k])
        state[f"v_{k}"] = np.zeros_like(params[k])
    return state


def optimizer_step(params, grads, state, lr, kind="adam", beta1=0.9, beta2=0.999,
                   eps=1e-8, mu=0.9):
    """原地更新 params 与 state。t 从 1 开始计数。只更新可学习参数。"""
    state["t"] += 1
    t = state["t"]
    for k in learnable_keys(params):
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
# 学习率调度（§2.5 余弦退火 + §3.3 的 1 epoch 线性 warm-up）
# --------------------------------------------------------------------------
def cosine_lr(progress, eta0, eta_min, total_epochs):
    """纯余弦（无 warm-up）：eta = eta_min + 0.5*(eta0-eta_min)*(1+cos(pi*progress/E))"""
    return eta_min + 0.5 * (eta0 - eta_min) * (1.0 + np.cos(np.pi * progress / total_epochs))


def lr_at(progress_epoch, eta0, eta_min, total_epochs, warmup_epochs=1.0,
          warmup_start_ratio=0.1):
    """progress_epoch 是**带小数**的 epoch 进度（epoch + step/steps_per_epoch）。

    §3.3：warm-up 1 epoch，η 从 η0/10 线性升到 η0；之后余弦退火到 η_min。
    把 warm-up 放在 epoch 内部（而不是整 epoch 台阶）是"1 epoch 线性 warm-up"的字面实现。
    """
    if warmup_epochs > 0 and progress_epoch < warmup_epochs:
        eta_start = eta0 * warmup_start_ratio
        return eta_start + (eta0 - eta_start) * (progress_epoch / warmup_epochs)
    span = max(total_epochs - warmup_epochs, 1e-9)
    g = min((progress_epoch - warmup_epochs) / span, 1.0)
    return cosine_lr(g * span, eta0, eta_min, span)


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def evaluate(params, X, y, batch_size=4096, l2=0.0, eps=BN_EPS, momentum=BN_MOMENTUM):
    """training=False 分批评估（用冻结的 running 统计）。返回 dict。"""
    n = len(y)
    correct = 0
    data_loss_sum = 0.0
    for s in range(0, n, batch_size):
        Xb, yb = X[s:s + batch_size], y[s:s + batch_size]
        logits, _ = forward(Xb, params, training=False, eps=eps, momentum=momentum)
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


def predict_batch(params, X, batch_size=4096, eps=BN_EPS, momentum=BN_MOMENTUM):
    out = np.empty(len(X), dtype=np.int64)
    for s in range(0, len(X), batch_size):
        logits, _ = forward(X[s:s + batch_size], params, training=False, eps=eps, momentum=momentum)
        out[s:s + batch_size] = logits.argmax(axis=1)
    return out


def grad_global_norm(grads):
    return float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
