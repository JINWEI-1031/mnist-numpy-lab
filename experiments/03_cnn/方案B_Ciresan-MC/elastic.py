"""路线 03 / 方案 B「Ciresan-MC」—— 弹性形变增强（Simard 2003 / Cireşan 2011，文档 §4.5）。

> **本模块是方案 B 的灵魂**（文档 §4.5 起首语：「本方案的灵魂」）。
> 它最初是为方案 A 的 EXP-03-A-06 消融写的（那里把它下放到方案 A 做 L1 单变量），
> 现在按文档原属位置在**方案 B 正式启用**；`make_augmented_elastic_affine()` 是本方案的主入口。

配方来源：03 文档 **§4.5**。五步（第 1–5 步，本文件逐条对应）：

1. 采样随机位移场  Δr, Δc ~ N(0,1)，形状 (28,28)，两张独立；
2. 高斯平滑        可分离一维核 g（长度 ≈ 6σ+1），批量写成 Δ' = G Δ Gᵀ
                   （G 是只依赖 σ 的 Toeplitz 矩阵 ⇒ 全局复用、两次 GEMM，
                     比逐行 np.convolve 快一个量级，且长度严格保持 28）；
3. 缩放强度        Δ'' = α · Δ' / std(Δ')（**逐张**归一化；α 单位 = 像素）；
4. 构造采样网格    r'_ij = i + Δ''_r,ij，c'_ij = j + Δ''_c,ij；
5. 双线性采样      复用 `preprocess.bilinear_sample`（自实现，越界**填 0**）。

★ 与仿射合成（文档 §4.5「组合方式」）：先采样仿射参数、再采样弹性场，
  两者合成到**同一个采样网格**，只做一次双线性采样（避免两次插值的模糊累积）。
  合成公式：仿射反向 p = A⁻¹(p' − t)，弹性把位移加在**目标网格**上
  ⇒ ur = R + Δ''_r − t_r，uc = C + Δ''_c − t_c，再乘 A⁻¹。
  （等价于"先仿射变换、再在输出空间做弹性形变"，是标准实现顺序。）

★ 执行位置：与仿射增强同为流水线第 ⑤ 位（④ /255 之后、⑥ 去斜之前）。
  理由与 A-05（TTA）同源：标准化后背景 = (0−μ)/σ ≈ −0.437 **不是 0**，
  而采样器对越界坐标是**填 0**（不是 clip 取值）⇒ 在标准化域做形变
  会把平移出来的空白填成"均值灰"，训练时从未出现过这种分布。

★ 与 A-04 的可比性门禁：copy0 的仿射参数采样顺序与 `augment.augment_batch(n_copies=2)`
  **完全一致**（同一条 rng 流、chunk 相同、先 copy0 后 copy1）
  ⇒ **copy0 与 A-04 的 copy0 逐位相同**（自测 `tmp/_03_elastic_selftest.py` 已证）
  ⇒ 变更点严格收敛到"copy1 是否叠加弹性场"这一件事上。

合规：仅 numpy + 标准库；可分离高斯平滑与双线性采样**全部自实现**
（未用 `scipy.ndimage.gaussian_filter` / `map_coordinates`）。
不引入任何外部数据（指南 §3 红线）：位移场是随机数，不是样本。
"""

import numpy as np

from augment import _affine_matrices, sample_params, to_uint8
from preprocess import CENTER, bilinear_sample, warp_affine

H = W = 28

# 目标网格（与 preprocess._RC 同口径：indexing='ij'，行优先）
_R = np.arange(H, dtype=np.float64).reshape(H, 1) * np.ones((1, W))
_C = np.ones((H, 1)) * np.arange(W, dtype=np.float64).reshape(1, W)


# --------------------------------------------------------------------------
# ② 可分离高斯平滑（自实现，文档 §4.5 第 2 步）
# --------------------------------------------------------------------------
def gaussian_kernel(sigma):
    """一维高斯核，长度 ⌈6σ⌉+1（文档：≈6σ+1），归一化 sum=1。"""
    r = int(round(3.0 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (g / g.sum()).astype(np.float32)


def smooth_matrix(sigma, n=H):
    """Toeplitz 矩阵 G[p,q] = g[p−q]（零填充 'same' 卷积），形状 (n,n)。

    一维卷积 (g*f)[p] = Σ_q g[p−q] f[q] ⇒ 矩阵形式 (G f)[p] = Σ_q G[p,q] f[q]。
    核比信号长时（σ=5 ⇒ L=31 > 28）`np.convolve(f, g, 'same')` 会返回长度 **31**，
    与本函数（严格 28×28）不同 —— 这是文档 §4.5 那句 "np.convolve(..., 'same')" 的坑，
    矩阵法没有这个歧义，也便于批量 GEMM。
    """
    g = gaussian_kernel(sigma)
    L = g.size
    c = L // 2
    p = np.arange(n)[:, None]
    q = np.arange(n)[None, :]
    k = (p - q) + c
    G = np.zeros((n, n), dtype=np.float32)
    m = (k >= 0) & (k < L)
    G[m] = g[k[m]]
    return G


_CACHE = {}


def smooth_matrix_cached(sigma, n=H):
    key = (round(float(sigma), 6), n)
    if key not in _CACHE:
        _CACHE[key] = smooth_matrix(sigma, n)
    return _CACHE[key]


# --------------------------------------------------------------------------
# ①③ 位移场：采样 + 平滑 + 强度缩放
# --------------------------------------------------------------------------
def sample_field(m, rng, sigma, n=H, dtype=np.float32):
    """返回 (dr, dc)：(m,n,n) **已平滑但未归一化**的位移场（两张独立）。

    批量 GEMM：D' = G D Gᵀ —— 沿列(i)一次、沿行(j)一次；G 只依赖 σ，全局复用。
    """
    G = smooth_matrix_cached(sigma, n)
    GT = np.ascontiguousarray(G.T)
    out = []
    for _ in range(2):
        D = rng.normal(0.0, 1.0, size=(m, n, n)).astype(dtype, copy=False)
        D = np.matmul(G, D)          # 沿列方向卷积
        D = np.matmul(D, GT)         # 沿行方向卷积
        out.append(np.ascontiguousarray(D, dtype=dtype))
    return out[0], out[1]


def scale_field(F, alpha):
    """③ 缩放强度：Δ'' = α·Δ'/std(Δ')，**逐张**归一化（α 单位 = 像素）。

    ⚠ **α 的两套口径（EXP-03-A-06 实测发现，见实验记录「文档修正 #4」）**：

    - **本函数（= 文档 §4.5 第 3 步的写法）**：归一化到 std(Δ'') == α ⇒ **α 就是位移场的标准差（像素）**。
    - **Simard 2003 / 流传的 `elastic_transform`（α=34–38, σ=4–8）**：α 直接乘在**未归一化**
      的平滑场上 ⇒ 实际位移 std = α · std(Δ')，而二维可分离高斯平滑会把 std 压到 ~0.03–0.065
      ⇒ **α_simard=34 只对应位移 std ≈ 0.6–1.3 px**（见 `simard_alpha_doc`）。

    两套口径相差 **20–34 倍**。实测：按文档口径取 α=20 px 时，形变副本与原始图的
    逐图相关系数已降到 **−0.56**、越界采样点 85% —— 那不是形变，是把图打散了。
    ⇒ 本模块统一用"**位移 std（像素）**"当主参数（即本函数的 α），
      与 Simard 口径的换算走 `simard_alpha_doc`。
    """
    F = np.asarray(F)
    s = F.reshape(F.shape[0], -1).std(axis=1)
    s = np.maximum(s, 1e-8).astype(F.dtype)
    return (F / s[:, None, None]) * np.float32(alpha)


def smoothed_std(sigma, n_samples=2048, seed=0):
    """N(0,1) 输入经二维可分离高斯平滑后的**逐元素** std（用于 α 口径换算）。"""
    fr, _ = sample_field(n_samples, np.random.default_rng(seed), sigma)
    return float(fr.std())


def simard_alpha_doc(alpha_simard, sigma, input_std=0.5773502691896258):
    """把 Simard 口径的 α（乘在未归一化平滑场上）换算成本模块口径的"位移 std（像素）"。

    `input_std` 默认 = uniform(−1,1) 的 std（Simard 原文的输入分布）；
    若用 N(0,1) 输入则传 1.0。
    """
    return float(alpha_simard) * float(input_std) * smoothed_std(sigma)


# --------------------------------------------------------------------------
# ④⑤ 合成采样：仿射 + 弹性，同一个网格只采样一次
# --------------------------------------------------------------------------
def warp_affine_elastic(X, A_inv, t, dr, dc):
    """out[i,j] = X( A⁻¹([i,j] + Δ_ij − t) )。

    X: (m,28,28) float32；A_inv: (m,2,2)；t: (m,2)；dr/dc: (m,28,28) 位移（像素）。
    dr=dc=0 时退化为 `preprocess.warp_affine`（同一套双线性采样器，越界填 0）。
    """
    m = X.shape[0]
    A_inv = np.asarray(A_inv, dtype=np.float64).reshape(m, 2, 2)
    t = np.asarray(t, dtype=np.float64).reshape(m, 2)
    dr = np.asarray(dr, dtype=np.float64).reshape(m, H, W)
    dc = np.asarray(dc, dtype=np.float64).reshape(m, H, W)
    ur = _R[None, :, :] + dr - t[:, 0, None, None]
    uc = _C[None, :, :] + dc - t[:, 1, None, None]
    a00 = A_inv[:, 0, 0][:, None, None]
    a01 = A_inv[:, 0, 1][:, None, None]
    a10 = A_inv[:, 1, 0][:, None, None]
    a11 = A_inv[:, 1, 1][:, None, None]
    rs = a00 * ur + a01 * uc
    cs = a10 * ur + a11 * uc
    return bilinear_sample(X, rs, cs)


def elastic_only(x01, rng, sigma, alpha, chunk=8000):
    """只做弹性形变（不含仿射）—— 探针与对照用。返回 (n,28,28) float32。"""
    x01 = np.asarray(x01, dtype=np.float32)
    out = np.empty_like(x01)
    n = x01.shape[0]
    eye = np.zeros((1, 2, 2), dtype=np.float64)
    eye[0, 0, 0] = 1.0
    eye[0, 1, 1] = 1.0
    zero = np.zeros((1, 2), dtype=np.float64)
    for s0 in range(0, n, chunk):
        e0 = min(s0 + chunk, n)
        m = e0 - s0
        fr, fc = sample_field(m, rng, sigma)
        fdr = scale_field(fr, alpha)
        fdc = scale_field(fc, alpha)
        out[s0:e0] = warp_affine_elastic(x01[s0:e0], np.repeat(eye, m, axis=0),
                                         np.repeat(zero, m, axis=0), fdr, fdc)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# 训练侧：与 A-04 同形（48k 原始 + 96k 副本），指定副本叠加弹性场
# --------------------------------------------------------------------------
def augment_batch_mixed(x01, rng, sigma=5.0, alpha=20.0, n_copies=2,
                        elastic_copies=(1,), chunk=8000, affine_kw=None):
    """x01: (n,28,28) float32 [0,1]（已过 ③④）→ (n*n_copies,28,28) float32。

    - 每份副本都先采样一组仿射参数（与 A-04 同分布、同 rng 消费顺序）；
    - `elastic_copies` 里列出的副本**额外**叠加一次弹性位移场；
    - 仿射与弹性**合成到同一网格、只采样一次**。
    返回顺序 `[copy0 的 n 张, copy1 的 n 张, ...]`（与 augment 一致，便于对齐标签）。
    """
    x01 = np.asarray(x01, dtype=np.float32)
    assert x01.ndim == 3 and x01.shape[1:] == (H, W)
    n = x01.shape[0]
    kw = dict() if affine_kw is None else dict(affine_kw)
    outs = [np.empty((n, H, W), dtype=np.float32) for _ in range(n_copies)]

    for s0 in range(0, n, chunk):
        e0 = min(s0 + chunk, n)
        xb = x01[s0:e0]
        m = e0 - s0
        for k in range(n_copies):
            dr, dc, theta, sc, sh = sample_params(m, rng, **kw)
            A = _affine_matrices(theta, sc, sh)
            A_inv = np.linalg.inv(A)
            c0 = np.array([CENTER, CENTER], dtype=np.float64)
            t = np.stack([CENTER + dr, CENTER + dc], axis=1) - (A @ c0)
            if k in elastic_copies:
                fr, fc = sample_field(m, rng, sigma)
                fdr = scale_field(fr, alpha)
                fdc = scale_field(fc, alpha)
                outs[k][s0:e0] = warp_affine_elastic(xb, A_inv, t, fdr, fdc)
            else:
                outs[k][s0:e0] = warp_affine(xb, A_inv, t)

    return np.clip(np.concatenate(outs, axis=0), 0.0, 1.0)


def make_augmented_mixed(x01, seed, sigma=5.0, alpha=20.0, n_copies=2,
                         elastic_copies=(1,), **kw):
    """一步到位：返回 (uint8 增强集, 来源原图下标)。"""
    rng = np.random.default_rng(seed)
    aug = augment_batch_mixed(x01, rng, sigma=sigma, alpha=alpha,
                              n_copies=n_copies, elastic_copies=elastic_copies, **kw)
    return to_uint8(aug), np.tile(np.arange(len(x01)), n_copies)


# --------------------------------------------------------------------------
# 方案 B 主入口（文档 §4.5「组合方式」：每张副本 = 仿射 + 弹性，合成一次采样）
# --------------------------------------------------------------------------
def make_augmented_elastic_affine(x01, seed, sigma=5.0, alpha=0.586, n_copies=5, **kw):
    """**所有**副本都叠加弹性场（方案 A 的 A-06 只在 copy1 上叠加）。

    文档 §4.5 原文：「每张增强副本：先采样一组仿射参数，再采样一次弹性场；
    两者合成到同一个采样网格，只做一次双线性采样」。

    ⚠ **alpha 的单位是「位移场 std（像素）」**，不是 Simard 口径的 α（见 `scale_field` 的
    文档修正 #4）。文档 §4.5 默认 α=20 / σ=5 是 **Simard 口径**，换算后
    `alpha = simard_alpha_doc(20, 5) ≈ 0.586 px`。
    """
    return make_augmented_mixed(x01, seed=seed, sigma=sigma, alpha=alpha,
                                n_copies=n_copies,
                                elastic_copies=tuple(range(n_copies)), **kw)
