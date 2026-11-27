"""路线 03 / 方案 A「Modern-LeNet」数据增强 —— 03 文档 §3.5（轻仿射）。

配方（文档 §3.5 表，本文件逐条对应）：

| 项 | 取值 |
|---|---|
| 种类 | 平移 Δr,Δc ~ U[−2,2] px；旋转 θ ~ U[−10°,10°]；缩放 s ~ U[0.9,1.1]；剪切 sh ~ U[−0.15,0.15] rad |
| 组合 | 每张原图**独立采样**一组 (Δ,θ,s,sh)，4 个变换**合成一个仿射矩阵后只采样一次** |
| 倍数 | **×2** = 每张原图 2 份副本（48k 原始 + 96k 增强 = 144k；文档按 54k 算 162k） |
| 顺序 | 在 ④ /255 之后、⑥ 去斜之前（去斜在增强之后，否则增强出的倾斜会被再校正掉） |
| 范围 | **只作用于 train split**；val / 10k test 零增强 |
| 时机 | **离线预生成一次**，存 uint8；epoch 内只 shuffle |

不做（文档明确）：高斯噪声 / 亮度扰动 / Cutout（MNIST 背景严格为 0 是强先验，加噪声实测常有害）；
弹性形变（留给方案 B）。

采样器复用 `preprocess.warp_affine` —— 与去斜共用同一份双线性实现，
保证"整条链路只插值一次"，且不存在两套采样代码的口径差异。

⚠ **合规状态（Q2 未答复）**：本模块已实现，但 `train.py` 的 `--aug` **默认为 0（关闭）**。
Q2「几何增强是否允许」未向助教确认前不启用（项目规范 §0：存疑先记 TODO，确认前不得使用）。

依赖：numpy。仅 numpy + 标准库。
"""

import numpy as np

from preprocess import CENTER, warp_affine
# ⚠ 不要在模块顶层 `from elastic import elastic_only`：elastic.py 也要用本文件的
# `_affine_matrices / sample_params / to_uint8`，顶层互引会循环导入。改在函数内延迟导入。

# 文档 §3.5 的四个变换幅度（默认值即文档值）
SHIFT_PX = 2.0
ROT_DEG = 10.0
SCALE_LO, SCALE_HI = 0.9, 1.1
SHEAR_RAD = 0.15


def sample_params(n, rng, shift_px=SHIFT_PX, rot_deg=ROT_DEG,
                  scale=(SCALE_LO, SCALE_HI), shear_rad=SHEAR_RAD):
    """采样 n 组 (dr, dc, theta, s, sh)。rng: np.random.Generator。"""
    dr = rng.uniform(-shift_px, shift_px, size=n)
    dc = rng.uniform(-shift_px, shift_px, size=n)
    theta = np.deg2rad(rng.uniform(-rot_deg, rot_deg, size=n))
    s = rng.uniform(scale[0], scale[1], size=n)
    sh = rng.uniform(-shear_rad, shear_rad, size=n)
    return dr, dc, theta, s, sh


def _affine_matrices(theta, s, sh):
    """合成 A = Sh @ R @ S（n,2,2）。顺序固定：先缩放 → 再旋转 → 最后剪切。"""
    n = len(theta)
    cos, sin = np.cos(theta), np.sin(theta)
    R = np.empty((n, 2, 2), dtype=np.float64)
    R[:, 0, 0] = cos
    R[:, 0, 1] = -sin
    R[:, 1, 0] = sin
    R[:, 1, 1] = cos
    S = np.zeros((n, 2, 2), dtype=np.float64)
    S[:, 0, 0] = s
    S[:, 1, 1] = s
    Sh = np.zeros((n, 2, 2), dtype=np.float64)
    Sh[:, 0, 0] = 1.0
    Sh[:, 0, 1] = sh           # 水平剪切（与去斜同一方向约定）
    Sh[:, 1, 1] = 1.0
    return Sh @ R @ S


def augment_batch(x01, rng, n_copies=2, shift_px=SHIFT_PX, rot_deg=ROT_DEG,
                  scale=(SCALE_LO, SCALE_HI), shear_rad=SHEAR_RAD, chunk=8000):
    """x01: (n,28,28) float32 [0,1]（**已过 ③④**，未过 ⑥⑦⑧）→ 增强后的 (n*n_copies,28,28) float32。

    返回顺序：`[copy0 的 n 张, copy1 的 n 张, ...]`（不是交错），便于与标签对齐。
    """
    x01 = np.asarray(x01, dtype=np.float32)
    assert x01.ndim == 3 and x01.shape[1:] == (28, 28)
    n = x01.shape[0]
    outs = [np.empty((n, 28, 28), dtype=np.float32) for _ in range(n_copies)]

    for s0 in range(0, n, chunk):
        e0 = min(s0 + chunk, n)
        xb = x01[s0:e0]
        m = e0 - s0
        for k in range(n_copies):
            dr, dc, theta, sc, sh = sample_params(m, rng, shift_px, rot_deg, scale, shear_rad)
            A = _affine_matrices(theta, sc, sh)
            A_inv = np.linalg.inv(A)
            c0 = np.array([CENTER, CENTER], dtype=np.float64)
            # 正向：p' = A·(p − c0) + c0 + Δ ⇒ 反向：p = A⁻¹(p' − t),  t = c0 + Δ − A·c0
            t = np.stack([CENTER + dr, CENTER + dc], axis=1) - (A @ c0)
            outs[k][s0:e0] = warp_affine(xb, A_inv, t)

    out = np.concatenate(outs, axis=0)
    return np.clip(out, 0.0, 1.0)


def to_uint8(x01):
    """[0,1] float32 → uint8（文档 §3.5：离线缓存用 uint8，省 4 倍内存）。"""
    return np.rint(np.clip(x01, 0.0, 1.0) * 255.0).astype(np.uint8)


def make_augmented(x01, seed, n_copies=2, **kw):
    """一步到位：给定 [0,1] 的 train 图与种子，返回 uint8 增强集（n*n_copies,28,28）。"""
    rng = np.random.default_rng(seed)
    aug = augment_batch(x01, rng, n_copies=n_copies, **kw)
    return to_uint8(aug), np.tile(np.arange(len(x01)), n_copies)   # 返回 (数据, 来源原图下标)


# --------------------------------------------------------------------------
# 方案 C 的 ×3 配方（03 文档 §5.5）：原始 : 仿射 : 弹性 = 1 : 1 : 1
# --------------------------------------------------------------------------
def make_augmented_c(x01, seed, n_extra=2, sigma=5.0, alpha=0.3, elastic_copies=(1,),
                     chunk=8000, **affine_kw):
    """返回 (uint8 增强集 (n*n_extra,28,28), 来源原图下标 (n*n_extra,))。

    与方案 B 的 `augment_batch_mixed` 的差别：**弹性和仿射不叠加**。
    文档 §5.5 写的是"54k 原始 + 54k 仿射 + 54k 弹性、三类各占 1/3"，
    而方案 B（§4.5）是"每张副本先仿射再叠弹性、合成到同一网格"——两者不是一回事。
    本函数按 §5.5 的字面配比实现：
      copy0 = 纯仿射（与方案 A §3.5 同分布）
      copy1 = 纯弹性（σ, 位移 std），不叠加仿射
    `alpha` 是**位移场 std（像素）**（文档修正 #4 换算后的口径，见 elastic.scale_field）。
    """
    from elastic import elastic_only          # 延迟导入，避开 augment ↔ elastic 循环

    x01 = np.asarray(x01, dtype=np.float32)
    assert x01.ndim == 3 and x01.shape[1:] == (28, 28), f"形状不符：{x01.shape}"
    if n_extra <= 0:
        return np.empty((0, 28, 28), dtype=np.uint8), np.empty(0, dtype=np.int64)

    ss = np.random.SeedSequence(seed)
    rngs = list(np.random.default_rng(s) for s in ss.spawn(n_extra))
    outs = []
    for k in range(n_extra):
        if k in elastic_copies:
            outs.append(to_uint8(elastic_only(x01, rngs[k], sigma, alpha, chunk=chunk)))
        else:
            outs.append(to_uint8(augment_batch(x01, rngs[k], n_copies=1, chunk=chunk,
                                               **affine_kw)))
    aug = np.concatenate(outs, axis=0)
    return aug, np.tile(np.arange(len(x01)), n_extra)
