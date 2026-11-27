"""路线 05 / 方案 A 的数据增强（文档 §6）：仿射扰动 ×4（T1 平移 / T2 旋转 / T3 缩放 / T4 切变）。

对应文档 `refs/expert_reports/05_feature_aug_solutions.md` §6.1–§6.2 / §7.5：

  - **执行位置**：P0 预处理之后、HOG 抽取之前（§6.1）。HOG/投影/zoning 都是**对像素定义的**变换，
    若先抽特征再"增强特征"，得到的不是真实形变样本的 HOG，而是被破坏的伪特征。
  - **配方（§7.5）**：每张原图生成 4 个增强样本；每个样本**独立地**从 {T1,T2,T3,T4} 中
    **随机抽 2 种并复合**。参数取文档 §6.2 表：
      T1 平移 Δu,Δv ~ U[−2.0, 2.0] px（亚像素，双线性）
      T2 旋转 θ ~ U[−10°, 10°]，绕画布中心
      T3 缩放 s ~ U[0.90, 1.10]，绕画布中心
      T4 切变 sh ~ U[−0.15, 0.15]（水平切变）
  - **作用范围**：**仅训练集**（§6.5 陷阱 2：验证集必须干净，否则验证准确率虚高、模型选择失效）。
  - **只采样一次**：4 个变换合成一个 2×2 矩阵后交给 `warp_affine`（复用 preprocess 的采样器），
    不做连续多次采样（避免累积插值模糊，且快 4 倍）。

⚠ 增强**只生成源自训练集本身的几何副本**，不引入任何外部数据（项目规范 §0 外部数据红线）。

代码来源说明（学术诚信）：仿射增强的思想来自 Simard et al., ICDAR 2003
（弹性形变出自该文；本文件只用其"几何扰动扩充训练集"的一般做法，弹性形变见 `elastic.py` 时另行标注）。
依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import numpy as np

from preprocess import warp_affine     # 复用 P0 的双线性采样器（同项目模块，非外部代码）

H = W = 28
CENTER = 13.5        # 画布几何中心（文档 §7.5 说"绕质心"；P0 已把质心居中，故取画布中心）
T2_DEG = 10.0        # 文档 §6.5 陷阱 1：旋转上限就是 ±10–12°，±30° 会把 6 变成 5、9 变成 0
T3_LO, T3_HI = 0.90, 1.10
T4_SH = 0.15
T1_SHIFT = 2.0

# 平移上限的取值提示（文档 §6.2：T1 亚像素平移）
NAMES = ["T1_shift", "T2_rot", "T3_scale", "T4_shear"]


def _forward_params(kind, rng, n):
    """返回 (A, b)：src = A @ dst + b（绝对坐标，2×2 与 2 维平移）。"""
    A = np.zeros((n, 2, 2), dtype=np.float64)
    b = np.zeros((n, 2), dtype=np.float64)
    A[:, 0, 0] = 1.0
    A[:, 1, 1] = 1.0
    if kind == 0:                                     # T1 平移
        b[:, 0] = rng.uniform(-T1_SHIFT, T1_SHIFT, size=n)
        b[:, 1] = rng.uniform(-T1_SHIFT, T1_SHIFT, size=n)
    elif kind == 1:                                   # T2 旋转（绕中心）
        th = np.deg2rad(rng.uniform(-T2_DEG, T2_DEG, size=n))
        c, s = np.cos(th), np.sin(th)
        A[:, 0, 0] = c
        A[:, 0, 1] = -s
        A[:, 1, 0] = s
        A[:, 1, 1] = c
        b[:, 0] = CENTER - (c * CENTER - s * CENTER)
        b[:, 1] = CENTER - (s * CENTER + c * CENTER)
    elif kind == 2:                                   # T3 缩放（绕中心）
        sc = rng.uniform(T3_LO, T3_HI, size=n)
        A[:, 0, 0] = sc
        A[:, 1, 1] = sc
        b[:, 0] = CENTER - sc * CENTER
        b[:, 1] = CENTER - sc * CENTER
    elif kind == 3:                                   # T4 水平切变（绕中心）
        sh = rng.uniform(-T4_SH, T4_SH, size=n)
        A[:, 0, 1] = sh
        b[:, 0] = -sh * CENTER
    else:
        raise ValueError(kind)
    return A, b


def _inv2(A):
    """(n,2,2) 逐样本求逆。"""
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    inv = np.empty_like(A)
    inv[:, 0, 0] = A[:, 1, 1] / det
    inv[:, 0, 1] = -A[:, 0, 1] / det
    inv[:, 1, 0] = -A[:, 1, 0] / det
    inv[:, 1, 1] = A[:, 0, 0] / det
    return inv


def augment_chunk(x01, rng, mult=4, n_pick=2):
    """x01: (n,28,28) float32 [0,1] → (n*mult, 28, 28) float32。

    每个增强样本独立抽 `n_pick`(=2) 种不同变换复合。**只采样一次**。
    """
    n = x01.shape[0]
    out = np.empty((n * mult, H, W), dtype=np.float32)
    pick_log = []
    for m in range(mult):
        A = np.zeros((n, 2, 2), dtype=np.float64)
        b = np.zeros((n, 2), dtype=np.float64)
        A[:, 0, 0] = 1.0
        A[:, 1, 1] = 1.0
        # 从 4 种里无放回抽 2 种（逐样本独立）
        kinds = np.argsort(rng.random((n, 4)), axis=1)[:, :n_pick]     # (n,2) 随机排列取前 2
        pick_log.append(kinds)
        for j in range(n_pick):
            kind = kinds[:, j]
            Aj = np.zeros((n, 2, 2), dtype=np.float64)
            bj = np.zeros((n, 2), dtype=np.float64)
            Aj[:, 0, 0] = 1.0
            Aj[:, 1, 1] = 1.0
            for k in range(4):
                sel = (kind == k)
                if not sel.any():
                    continue
                Ak, bk = _forward_params(k, rng, int(sel.sum()))
                Aj[sel] = Ak
                bj[sel] = bk
            # 复合：src = Aj @ (A @ dst + b) + bj
            A = np.einsum("nij,njk->nik", Aj, A)
            b = np.einsum("nij,nj->ni", Aj, b) + bj
        # warp_affine 语义：out[dst] = X(A_inv @ (dst − t))；
        # 需要 src = A^{-1}·dst − A^{-1}·b ⇒ A_inv = A^{-1}，t = b
        out[m * n:(m + 1) * n] = warp_affine(x01, _inv2(A), b)
    return out, np.concatenate(pick_log, axis=0)


def augment_all(x01, seed, mult=4, block=8192, sink=print):
    """分块生成，返回 (N*mult,28,28)。`block` 控制峰值内存。"""
    rng = np.random.default_rng(seed)
    n = x01.shape[0]
    out = np.empty((n * mult, H, W), dtype=np.float32)
    for s in range(0, n, block):
        e = min(s + block, n)
        out[s * mult:e * mult], _ = augment_chunk(x01[s:e], rng, mult=mult)
        if sink is not None:
            sink(f"    增强 {e}/{n}")
    return out
