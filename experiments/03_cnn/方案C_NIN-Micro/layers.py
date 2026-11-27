"""路线 03 / 方案 A「Modern-LeNet」层实现：全部手写前向 + 反向，仅依赖 numpy。

方案来源 `refs/expert_reports/03_cnn_solutions.md`：

| 本文件函数 | 文档位置 | 公式要点 |
|---|---|---|
| `im2col_indices` / `conv_forward` / `conv_backward` | §3.2(f) + §6.6 优化 1/3 | 一张 GEMM 做卷积；`dW = dỸᵀ X̃`、`dX = col2im(dỸ W̃)`；**col2im 必须累加** |
| `maxpool_forward` / `maxpool_backward` | §3.2(e) | argmax ∈ {0..ph*pw-1} 路由，梯度只给获胜位置 |
| `bn2d_forward` / `bn2d_backward` | §3.2(g) | Ioffe & Szegedy 2015 Algorithm 1 六条公式，编码用 CS231n 紧凑式 |
| `fc_forward` / `fc_backward` | §3.2(b) | `Y = XW + b`；`dW = Xᵀ dY`, `db = Σ dY`, `dX = dY Wᵀ` |
| `dropout_forward` / `dropout_backward` | §3.2(c) | Inverted：`Y = M⊙X/p`，反向同一 mask 同一缩放；推理期恒等 |
| `relu_backward` | §3.2(d) | `dX = dY ⊙ 1[X>0]`（X=0 处次梯度取 0） |

合规（作业第 3 节红线）：无自动微分、无现成层、无库优化器、无 scipy/sklearn/torch。
所有张量按文档 §1.2 约定走 **NCHW**。
"""

import numpy as np

# §3.2(g)：BN 推理期路由依赖 EMA 得到的 running_mean / running_var
BN_EPS = 1e-5
# §3.2(g) 原文给了 0.9 的公式（EMA: 0.9·pop + 0.1·batch），但紧接着明确
# "也有实现用更慢的 0.99，在 MNIST 上差别不大，**建议 0.99 让统计量更稳**"。
# 这里采纳文档建议值 0.99（按 EMA 惯例：running ← 0.99·running + 0.01·batch）。
BN_MOMENTUM = 0.99


# --------------------------------------------------------------------------
# 卷积：im2col + 单次 GEMM（§3.2(f)、§6.6 第 1/3 条）
# --------------------------------------------------------------------------
def im2col_indices(C, H, W, kh, kw, stride=1, pad=0):
    """预计算 im2col 索引表，形状 (C*kh*kw, Ho*Wo)，**整批共享，不依赖数据**。

    Ho = 1 + (H + 2p - kh) // s，Wo 同理（文档 §3.2(f)）。
    平坦下标按 padded 图像的每通道连续排布：((c*Hp + r)*Wp + col)。
    """
    Hp, Wp = H + 2 * pad, W + 2 * pad
    if (H + 2 * pad - kh) < 0 or (W + 2 * pad - kw) < 0:
        raise ValueError(f"核 {kh}x{kw} 大于 padding 后输入 {Hp}x{Wp}")
    Ho = 1 + (H + 2 * pad - kh) // stride
    Wo = 1 + (W + 2 * pad - kw) // stride

    c = np.arange(C).reshape(C, 1, 1, 1, 1)
    a = np.arange(kh).reshape(1, kh, 1, 1, 1)          # 核内行偏移
    b = np.arange(kw).reshape(1, 1, kw, 1, 1)          # 核内列偏移
    i = np.arange(Ho).reshape(1, 1, 1, Ho, 1)          # 输出行
    j = np.arange(Wo).reshape(1, 1, 1, 1, Wo)          # 输出列
    rows = i * stride + a                              # (1,kh,1,Ho,1)
    cols = j * stride + b                              # (1,1,kw,1,Wo)
    idx = ((c * Hp + rows) * Wp + cols)                # (C,kh,kw,Ho,Wo)
    return np.ascontiguousarray(idx.reshape(C * kh * kw, Ho * Wo)), Ho, Wo


def conv_forward(X, W, b, stride=1, pad=0, indices=None):
    """① 零填充 → ② im2col → ③ 核拉成行 → ④ 一个 GEMM。

    X: (N,C,H,W)  W: (F,C,kh,kw)  b: (F,)  →  Y: (N,F,Ho,Wo)
    `indices` 传入 (`im2col_indices` 的返回值) 可省掉每 batch 重建索引表（§6.6 第 1 条）。
    """
    N, C, H, Wd = X.shape
    F, Ck, kh, kw = W.shape
    assert Ck == C, f"卷积核通道 {Ck} != 输入通道 {C}"
    if indices is None:
        idx, Ho, Wo = im2col_indices(C, H, Wd, kh, kw, stride, pad)
    else:
        idx, Ho, Wo = indices

    if pad:
        Xp = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    else:
        Xp = X
    cols = Xp.reshape(N, C * (H + 2 * pad) * (Wd + 2 * pad))[:, idx]   # (N, C*kh*kw, Ho*Wo)
    cols = cols.transpose(0, 2, 1).reshape(N * Ho * Wo, C * kh * kw)   # X̃
    Wr = W.reshape(F, C * kh * kw)                                     # W̃
    out = cols @ Wr.T + b.reshape(1, F)                                # (N*HoWo, F)
    Y = out.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)                # (N,F,Ho,Wo)
    return Y, (cols, Wr, X.shape, W.shape, (Ho, Wo), idx, pad, stride)


def conv_backward(dY, cache):
    """给定 dY (N,F,Ho,Wo)，返回 (dX, dW, db)。

    dW̃ = dỸᵀ X̃（再 reshape 回 (F,C,kh,kw)）；dX̃ = dỸ W̃（再 **累加**回 dXpad）；db = Σ dY。
    ★ `np.add.at` 是必须的：感受野重叠使得同一像素被多个梯度块贡献，直接赋值会丢掉重叠项，
    这正是文档 §3.8 风险②「col2im 忘记累加（梯度错但不报错）」所指。
    """
    cols, Wr, xshape, wshape, (Ho, Wo), idx, pad, stride = cache
    N, C, H, Wd = xshape
    F, Ck, kh, kw = wshape
    dYf = dY.transpose(0, 2, 3, 1).reshape(N * Ho * Wo, F)             # dỸ

    dW = (dYf.T @ cols).reshape(F, Ck, kh, kw)
    db = dYf.sum(axis=0)
    dcols = dYf @ Wr                                                   # (N*HoWo, C*kh*kw)
    dcols = dcols.reshape(N, Ho * Wo, C * kh * kw).transpose(0, 2, 1)  # (N, Ckhkw, HoWo)

    Hp, Wp = H + 2 * pad, Wd + 2 * pad
    dXp_flat = np.zeros((N, C * Hp * Wp), dtype=dcols.dtype)
    for n in range(N):
        np.add.at(dXp_flat[n], idx, dcols[n])                          # ★ 累加，不是赋值
    dXp = dXp_flat.reshape(N, C, Hp, Wp)
    dX = dXp[:, :, pad:pad + H, pad:pad + Wd] if pad else dXp
    return np.ascontiguousarray(dX), dW, db


# --------------------------------------------------------------------------
# MaxPool：argmax 路由（§3.2(e)）
# --------------------------------------------------------------------------
def _windows(X, kh, kw, stride):
    """把 (N,C,H,W) 展成 (N,C,Ho,Wo,kh,kw) 的窗口视图（as_strided 只读视图，不复制数据）。"""
    N, C, H, W = X.shape
    Ho = 1 + (H - kh) // stride
    Wo = 1 + (W - kw) // stride
    if Ho <= 0 or Wo <= 0:
        raise ValueError(f"池化窗口 {kh}x{kw} 大于输入 {H}x{W}")
    s = X.strides
    return np.lib.stride_tricks.as_strided(
        X, shape=(N, C, Ho, Wo, kh, kw),
        strides=(s[0], s[1], s[2] * stride, s[3] * stride, s[2], s[3]),
        writeable=False,
    )


def maxpool_forward(X, kh=2, kw=2, stride=2):
    """返回 (Y, cache)。cache 里有 argmax 平坦索引附加形状，供反向路由。"""
    N, C, H, W = X.shape
    win = _windows(X, kh, kw, stride)                    # (N,C,Ho,Wo,kh,kw)
    Ho, Wo = win.shape[2], win.shape[3]
    flat = win.reshape(N, C, Ho, Wo, kh * kw)
    arg = flat.argmax(axis=-1)                           # (N,C,Ho,Wo) uint8 级索引
    Y = flat.max(axis=-1)
    return Y, (arg, (N, C, H, W), (Ho, Wo), (kh, kw), stride)


def maxpool_backward(dY, cache):
    """梯度只流向窗口内的获胜位置，其余为 0；窗口重叠处自然累加（stride < size 时）。"""
    arg, (N, C, H, W), (Ho, Wo), (kh, kw), stride = cache
    dwin = np.zeros((N, C, Ho, Wo, kh * kw), dtype=dY.dtype)
    np.put_along_axis(dwin, arg[..., None], dY[..., None], axis=-1)
    dwin = dwin.reshape(N, C, Ho, Wo, kh, kw)
    dX = np.zeros((N, C, H, W), dtype=dY.dtype)
    for a in range(kh):
        for b in range(kw):
            dX[:, :, a:a + Ho * stride:stride, b:b + Wo * stride:stride] += dwin[:, :, :, :, a, b]
    return dX


# --------------------------------------------------------------------------
# BatchNorm2d（§3.2(g)）：按通道把 (N,H,W) 展平成一个 mini-batch 维
# --------------------------------------------------------------------------
def bn2d_forward(X, gamma, beta, running_mean, running_var,
                 training=True, update_running=None, eps=BN_EPS, momentum=BN_MOMENTUM):
    """X: (N,C,H,W) → (Y, cache)。

    training=True  → 用 batch 统计，并（默认）EMA 累积 running 统计
    training=False → 用冻结的 running_mean/running_var（推理/验证/测试）
    `update_running` 显式传 False 用于梯度校验：差分两次前向绝不能改写模型状态（§7.3 坑 2）。
    """
    if update_running is None:
        update_running = training
    if training:
        mu = X.mean(axis=(0, 2, 3))          # (C,) 总体均值（1/m_b）
        var = X.var(axis=(0, 2, 3))          # (C,) 总体方差，与论文 Algorithm 1 一致
        if update_running:
            running_mean *= momentum
            running_mean += (1.0 - momentum) * mu
            running_var *= momentum
            running_var += (1.0 - momentum) * var
    else:
        mu, var = running_mean, running_var
    shape = (1, -1, 1, 1)
    inv = 1.0 / np.sqrt(var + eps)
    Xhat = (X - mu.reshape(shape)) * inv.reshape(shape)
    Y = gamma.reshape(shape) * Xhat + beta.reshape(shape)
    return Y, (Xhat, inv.reshape(shape), mu.reshape(shape), var.reshape(shape), gamma.reshape(shape))


def bn2d_backward(dY, cache):
    """紧凑式（文档 §3.2(g) 末）：令 Q = ∂L/∂Y ⊙ γ，
    ∂L/∂X = (γ/m_b)·inv·[m_b·Q − ΣQ − X̂⊙Σ(Q⊙X̂)]，dγ = Σ(dY⊙X̂)，dβ = Σ dY。
    """
    Xhat, inv, mu, var, gamma = cache
    m_b = dY.size / gamma.size                    # N*H*W
    dbeta = dY.sum(axis=(0, 2, 3))
    dgamma = (dY * Xhat).sum(axis=(0, 2, 3))
    Q = dY * gamma
    sum_Q = Q.sum(axis=(0, 2, 3)).reshape(1, -1, 1, 1)
    sum_QU = (Q * Xhat).sum(axis=(0, 2, 3)).reshape(1, -1, 1, 1)
    dX = (inv / m_b) * (m_b * Q - sum_Q - Xhat * sum_QU)
    return dX, dgamma, dbeta


# --------------------------------------------------------------------------
# 全连接 / ReLU / Inverted Dropout（§3.2 b/c/d）
# --------------------------------------------------------------------------
def fc_forward(X, W, b):
    """X: (N,din)  W: (din,dout)  b: (dout,) → (N,dout)（与路线 02 的 W 形状约定保持一致）。"""
    return X @ W + b, (X, W)


def fc_backward(dY, cache):
    X, W = cache
    return dY @ W.T, X.T @ dY, dY.sum(axis=0)


def flatten_forward(X):
    """(N,C,H,W) → (N,C*H*W)，C-order（§1.2）。反向就是 reshape。"""
    return X.reshape(X.shape[0], -1), X.shape


def relu_backward(dY, X):
    return dY * (X > 0)


def dropout_forward(X, keep_p, training=True, rng=None, mask=None):
    """Inverted dropout：`Y = M⊙X/p`（p = keep_p 为**保留率**）。

    - training=False 时返回 X 自身、**不产生 mask**（推理期用 dropout 是头号 bug，见路线 02 §4.10）
    - `mask` 用于梯度校验固定随机路径（§7.3 坑 2）
    """
    if (not training) or keep_p >= 1.0:
        return X, None
    if mask is None:
        mask = (rng.random(X.shape) < keep_p).astype(X.dtype) / keep_p
    return X * mask, mask


def dropout_backward(dY, mask, keep_p):
    return dY * mask if mask is not None else dY


# --------------------------------------------------------------------------
# 方案 C 新增三层（文档 §5.2 (i) / (j) / (k)）
# --------------------------------------------------------------------------
def conv1x1_forward(X, W, b):
    """1×1 卷积的 **reshape 快路径**（§5.2(i)、§5.8 风险④、§6.6 优化第 4 条）。

    X: (N,C,H,W)  W: (F,C,1,1)  b: (F,)  →  Y: (N,F,H,W)

    k=1 时 im2col 退化：无 pad、无重叠（col2im 无需 `np.add.at` 累加），
    X̃ 就是 `X.transpose(0,2,3,1).reshape(N·HW, C)`。等价但省掉 9×(k=3 时)
    的内存放大与 gather 开销 —— 文档实测"误走通用 im2col 会慢 3 倍"。
    """
    N, C, H, Wd = X.shape
    F, Ck, kh, kw = W.shape
    assert (kh, kw) == (1, 1), f"conv1x1 收到核 {kh}x{kw}"
    assert Ck == C, f"1×1 卷积核通道 {Ck} != 输入通道 {C}"
    Xt = X.transpose(0, 2, 3, 1).reshape(N * H * Wd, C)      # X̃ (N·HW, C)
    Wr = W.reshape(F, C)                                      # W̃ (F, C)
    out = Xt @ Wr.T + b.reshape(1, F)
    Y = out.reshape(N, H, Wd, F).transpose(0, 3, 1, 2)       # (N,F,H,W)
    return np.ascontiguousarray(Y), (Xt, Wr, X.shape)


def conv1x1_backward(dY, cache):
    """dW = dỸᵀ X̃ (F,C)；db = Σ dỸ；dX = (dỸ W̃) 直接 reshape 回 NCHW（无重叠 ⇒ 无需累加）。

    与 `conv_backward(k=1)` 数学等价，梯度校验里两者会互验（见 gradcheck Step 3b）。
    """
    Xt, Wr, xshape = cache
    N, C, H, Wd = xshape
    F = Wr.shape[0]
    dYf = dY.transpose(0, 2, 3, 1).reshape(N * H * Wd, F)     # dỸ
    dW = (dYf.T @ Xt).reshape(F, C, 1, 1)
    db = dYf.sum(axis=0)
    dXt = dYf @ Wr                                            # (N·HW, C)
    dX = dXt.reshape(N, H, Wd, C).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(dX), dW, db


def gap_forward(A):
    """Global Average Pooling（§5.2(j)）：A: (N,C,H,W) → S: (N,C)，对 (H,W) 取均值。无参数。"""
    assert A.ndim == 4, f"GAP 输入必须是 4D (N,C,H,W)，得到 {A.shape}"
    return A.mean(axis=(2, 3)), A.shape


def gap_backward(dS, shape):
    """∂L/∂A[n,c,i,j] = (1/HW)·∂L/∂S[n,c] —— add 门的**均匀分配**（分母是 HW，不是 N）。

    梯度被摊薄 HW=49 倍，这正是 GAP 作为结构化正则项的作用机制（§5.2(j)）。
    """
    N, C, H, Wd = shape
    assert dS.shape == (N, C), f"dS 形状 {dS.shape} != ({N},{C})"
    return (dS / (H * Wd)).reshape(N, C, 1, 1) * np.ones((1, 1, H, Wd), dtype=dS.dtype)


def dropout2d_forward(X, keep_p, training=True, rng=None, mask=None):
    """逐通道 Inverted Dropout（§5.2(k)）：mask 形状 **(N,C,1,1)**，整张语义图一起丢。

    §5.8 风险③：mask 形状写错会**静默退化**成逐元素 dropout（不报错、梯度也对、
    只是正则化语义变了） ⇒ 这里用形状断言硬挡。
    """
    if (not training) or keep_p >= 1.0:
        return X, None
    N, C = X.shape[0], X.shape[1]
    if mask is None:
        mask = (rng.random((N, C, 1, 1)) < keep_p).astype(X.dtype) / keep_p
    assert mask.shape == (N, C, 1, 1), \
        f"Dropout2d mask 必须是 (N,C,1,1)=({N},{C},1,1)，得到 {mask.shape}"
    return X * mask, mask


def dropout2d_backward(dY, mask):
    return dY * mask if mask is not None else dY
