"""路线 05 / 方案 A 的特征工程（文档 §5）：HOG(324) + 投影直方图(112) + zoning(69) + 全局矩(10) = 515 维。

对应文档 `refs/expert_reports/05_feature_aug_solutions.md`：
  §5.1 HOG（本路线主特征）/ §5.3 投影直方图 / §5.4 Zoning / §5.6 全局矩 / §5.8 拼接与标准化

**全部为确定性图像变换，不是学习算法** —— 合规（文档 §1.2 判定表第一行）。
PCA / z-score 放在 `pipeline.py`（它们需要"在训练集上拟合"，属于状态，不能混在无状态变换里）。

实现要点（文档 §5.1.3 / §12.1 强调"批量化是必须的，不是可选优化"）：
  - 全程 (N,28,28) 批量向量化，无 Python 双层循环；
  - HOG 的软分箱不用 `np.add.at`（慢），改成 **9 次 (N,28,28) 的 where + reshape+sum**；
  - 投影直方图改成**一次 GEMM**（预生成 784→112 的固定 0/1 投影矩阵），
    比逐图 bincount 更省内存且完全可向量化；
  - 逐块处理（block 默认 2048），把峰值内存压在几十 MB 量级。

代码来源说明（学术诚信）：HOG 的参数（cell 7×7 / block 2×2 / 9 bin signed 0–360 / L2-hys）
来自 Dalal & Triggs, CVPR 2005, DOI 10.1109/CVPR.2005.177；投影 / zoning / 矩的定义来自文档 §5.3–§5.6。
均为**公开方法的自行实现**，无外部代码复制。
依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

H = W = 28
N_PIX = H * W

# --------------------------------------------------------------------------
# 各部件的维度（文档 §5.8 维度总表：方案 A → 324 + 112 + 69 + 10 = 515）
# --------------------------------------------------------------------------
DIMS = {"hog": 324, "proj": 112, "zoning": 69, "moment": 10, "pixel": 784}
# §10.1 消融阶梯的第 0–3 行要"原始 784 像素 /255"做对照组，
# 故 `pixel` 也是一个可选部件（只给消融用，方案 A 定档的 PARTS 不含它）。
PARTS = ["hog", "proj", "zoning", "moment"]
OFFSET = {}
_o = 0
for _p in PARTS:
    OFFSET[_p] = _o
    _o += DIMS[_p]
D_RAW = _o            # 515


# --------------------------------------------------------------------------
# §5.1 HOG：cell 7×7 / block 2×2 / 9 bin signed 0–360 / 软分箱 / L2-hys
# --------------------------------------------------------------------------
def hog_block(x):
    """x: (n,28,28) float32 [0,1] → (n,324) float32。"""
    n = x.shape[0]
    # 梯度算子 [-1,0,1] 中心差分（文档 §5.1.1：Dalal & Triggs 实测最简单的算子最好）
    gu = np.zeros_like(x)
    gv = np.zeros_like(x)
    gu[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]     # 沿列（水平）差分
    gv[:, 1:-1, :] = x[:, 2:, :] - x[:, :-2, :]     # 沿行（垂直）差分
    mag = np.hypot(gu, gv)
    # 有符号 0–360°（文档：6/9 与 2/5 的差异在方向**符号**上，用 unsigned 会丢信息）
    ang = (np.degrees(np.arctan2(gv, gu)) + 360.0) % 360.0

    b = ang * (9.0 / 360.0)                          # 9 bin，每 bin 40°
    fl = np.floor(b)
    b0 = fl.astype(np.int64) % 9
    b1 = (b0 + 1) % 9
    w1 = b - fl
    w0 = 1.0 - w1
    m0 = (mag * w0).astype(np.float32)
    m1 = (mag * w1).astype(np.float32)

    # cell 直方图：(28,28) → (4,7,4,7) → 对 (1,3) 轴求和 → (4,4,9)
    cells = np.empty((n, 4, 4, 9), dtype=np.float32)
    for t in range(9):
        v = np.where(b0 == t, m0, np.float32(0.0)).reshape(n, 4, 7, 4, 7).sum(axis=(2, 4))
        v += np.where(b1 == t, m1, np.float32(0.0)).reshape(n, 4, 7, 4, 7).sum(axis=(2, 4))
        cells[:, :, :, t] = v

    # block 归一化 L2-hys：2×2 cell，stride 1 cell → 3×3 block × 36 = 324
    blocks = sliding_window_view(cells, (2, 2, 9), axis=(1, 2, 3)).reshape(n, 3, 3, -1)
    blocks = blocks / np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), 1e-6)
    blocks = np.minimum(blocks, np.float32(0.2))     # clip（hys 的 "hysteresis" 步）
    blocks = blocks / np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), 1e-6)
    return blocks.reshape(n, -1)


# --------------------------------------------------------------------------
# §5.3 投影直方图：行 / 列 / 主对角 / 副对角，各 28 bin，各自 L1 归一化 → 112
# --------------------------------------------------------------------------
def _build_proj_matrix():
    """(784, 112) 的 0/1 投影矩阵：一次 GEMM 算出 4 条投影。

    主/副对角各有 55 条对角线，压到 28 bin：bin = floor(diag * 28 / 55)（55 ≥ 28 ⇒ 每 bin 非空）。
    """
    uu, vv = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    P = np.zeros((N_PIX, 112), dtype=np.float32)
    P[np.arange(N_PIX), uu.ravel()] = 1.0                                   # 行投影 0..27
    P[np.arange(N_PIX), 28 + vv.ravel()] = 1.0                              # 列投影 28..55
    P[np.arange(N_PIX), 56 + ((uu + vv).ravel() * 28) // 55] = 1.0          # 主对角 56..83
    P[np.arange(N_PIX), 84 + ((uu - vv + 27).ravel() * 28) // 55] = 1.0     # 副对角 84..111
    return P


_PROJ_MAT = _build_proj_matrix()


def proj_block(x):
    """x: (n,28,28) float32 → (n,112) float32。每条投影各自 L1 归一化（消笔画粗细差异）。"""
    p = x.reshape(x.shape[0], -1) @ _PROJ_MAT                     # (n,112)
    p = p.reshape(p.shape[0], 4, 28)
    p = p / (p.sum(axis=2, keepdims=True) + 1e-6)
    return p.reshape(p.shape[0], -1).astype(np.float32)


# --------------------------------------------------------------------------
# §5.4 Zoning：2×2 + 4×4 + 7×7 网格密度（除以格面积）→ 69
# --------------------------------------------------------------------------
def zoning_block(x):
    """x: (n,28,28) float32 → (n,69) float32。等价于手写版多尺度 average pooling。"""
    n = x.shape[0]
    outs = []
    for g in (2, 4, 7):
        s = H // g
        outs.append((x.reshape(n, g, s, g, s).sum(axis=(2, 4)) / float(s * s)).reshape(n, -1))
    return np.concatenate(outs, axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# §5.6 全局矩（10 维）
# --------------------------------------------------------------------------
def moment_block(x):
    """x: (n,28,28) float32 [0,1] → (n,10) float32。

    取文档 §5.6 列表中的 8 项 + Hu 前 2 项：
      0 前景占比（灰度加权）     1 log 长宽比        2 质心偏移 u      3 质心偏移 v
      4 log(μ20/μ02)            5 归一化协方差 μ11   6 填充率          7 log(周长/面积)
      8 Hu1（log 压缩）         9 Hu2（log 压缩）

    文档列表里的"最大连通域占比"需连通域标记、纯 NumPy 批量化代价高，
    按 §5.5 的同一取舍原则（放弃骨架化 / 链码 / 完整连通域）换成 Hu2 —— **维度仍是 10**。
    """
    n = x.shape[0]
    xf = x.reshape(n, -1)
    mx = xf.max(axis=1)
    mask = (xf > (0.5 * mx)[:, None]).reshape(n, H, W)
    msum = mask.reshape(n, -1).sum(axis=1).astype(np.float64)

    # bbox 与填充率
    mu_ = mask.any(axis=2)
    mv_ = mask.any(axis=1)
    empty = ~mu_.any(axis=1)
    u0 = mu_.argmax(axis=1)
    u1 = H - 1 - mu_[:, ::-1].argmax(axis=1)
    v0 = mv_.argmax(axis=1)
    v1 = W - 1 - mv_[:, ::-1].argmax(axis=1)
    bh = (u1 - u0 + 1).astype(np.float64)
    bw = (v1 - v0 + 1).astype(np.float64)
    bbox_area = np.maximum(bh * bw, 1.0)

    # 灰度加权矩（与 preprocess.moments_2nd 同款权重 w = max(x,0)）
    w = np.maximum(x, 0.0).astype(np.float64)
    mass = w.sum(axis=(1, 2))
    safe = np.where(mass > 0, mass, 1.0)
    R = np.broadcast_to(np.arange(H, dtype=np.float64)[None, :, None], (n, H, W))
    C = np.broadcast_to(np.arange(W, dtype=np.float64)[None, None, :], (n, H, W))
    rbar = (w * R).sum(axis=(1, 2)) / safe
    cbar = (w * C).sum(axis=(1, 2)) / safe
    dr = R - rbar[:, None, None]
    dc = C - cbar[:, None, None]
    mu20 = (dr * dr * w).sum(axis=(1, 2)) / safe
    mu02 = (dc * dc * w).sum(axis=(1, 2)) / safe
    mu11 = (dr * dc * w).sum(axis=(1, 2)) / safe
    mu30 = (dr ** 3 * w).sum(axis=(1, 2)) / safe
    mu03 = (dc ** 3 * w).sum(axis=(1, 2)) / safe
    mu21 = (dr * dr * dc * w).sum(axis=(1, 2)) / safe
    mu12 = (dr * dc * dc * w).sum(axis=(1, 2)) / safe

    # Hu 不变矩（归一化中心矩 η_ij = μ_ij / mass^((i+j)/2 + 1)）
    m00 = np.maximum(mass, 1e-9)
    n20 = mu20 / (m00 ** 2)
    n02 = mu02 / (m00 ** 2)
    n11 = mu11 / (m00 ** 2)
    n30 = mu30 / (m00 ** 2.5)
    n03 = mu03 / (m00 ** 2.5)
    n21 = mu21 / (m00 ** 2.5)
    n12 = mu12 / (m00 ** 2.5)
    hu1 = n20 + n02
    hu2 = (n20 - n02) ** 2 + 4.0 * n11 ** 2

    # 周长：前景像素中"四邻域至少有一个是背景"的个数
    pad = np.pad(mask, ((0, 0), (1, 1), (1, 1)), constant_values=False)
    nb = pad[:, :-2, 1:-1] | pad[:, 2:, 1:-1] | pad[:, 1:-1, :-2] | pad[:, 1:-1, 2:]
    perim = (mask & ~nb).reshape(n, -1).sum(axis=1).astype(np.float64)

    def slog(v):
        return np.sign(v) * np.log10(np.abs(v) + 1e-8)

    cols = np.empty((n, 10), dtype=np.float32)
    cols[:, 0] = xf.mean(axis=1)
    cols[:, 1] = slog(bh / bw)
    cols[:, 2] = (rbar - 13.5) / H
    cols[:, 3] = (cbar - 13.5) / W
    cols[:, 4] = slog(mu20 / np.maximum(mu02, 1e-9))
    cols[:, 5] = mu11 / (mu20 + mu02 + 1e-9)
    cols[:, 6] = msum / bbox_area
    cols[:, 7] = slog(perim / np.maximum(msum, 1.0))
    cols[:, 8] = slog(hu1)
    cols[:, 9] = slog(hu2)
    if empty.any():
        cols[empty] = 0.0
    return cols


# --------------------------------------------------------------------------
# 拼接 + 分块抽取
# --------------------------------------------------------------------------
def raw_pixels(x):
    """N0 基线 / 消融阶梯第 0–3 行用：原始 784 像素（已 /255）。"""
    return x.reshape(x.shape[0], -1).astype(np.float32, copy=False)


_BLOCK_FUNCS = {"hog": hog_block, "proj": proj_block, "zoning": zoning_block,
                "moment": moment_block, "pixel": raw_pixels}


def extract(x01, parts=PARTS, block=2048, out=None, dtype=np.float32):
    """x01: (N,28,28) float32 [0,1] → (N, D) float32，D = Σ DIMS[parts]。

    `out` 可传入 np.memmap 或其他预分配数组（大矩阵写盘用，避免同时持有多份）。
    """
    parts = list(parts)
    D = sum(DIMS[p] for p in parts)
    N = x01.shape[0]
    if out is None:
        out = np.empty((N, D), dtype=dtype)
    assert out.shape == (N, D), f"out 形状 {out.shape} != {(N, D)}"
    for s in range(0, N, block):
        e = min(s + block, N)
        xb = np.ascontiguousarray(x01[s:e])
        pieces = [_BLOCK_FUNCS[p](xb) for p in parts]
        out[s:e] = np.concatenate(pieces, axis=1).astype(dtype, copy=False)
    return out
