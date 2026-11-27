"""方案 A 的预处理流水线 + 自实现 PCA。

预处理链（与 01 文档 §4.4 一致，顺序固定）：
    读图(uint8,28,28) → 极性校正 → /255 → 去斜 → 质心居中 → [仅 TRAIN：×9 平移增强]
    → reshape(784) → PCA-64
训练与推理共用同一个 `Preprocessor.transform()`，杜绝手写两遍（01 文档 §4.10-R1 / §12-2）。

去斜与仿射 warp 全部自实现（反向映射 + 双线性），不引 scipy / cv2。
PCA 自实现（协方差技巧 + np.linalg.eigh），不引 sklearn.decomposition.PCA。
"""

import numpy as np

AR28 = np.arange(28, dtype=np.float32)
R_GRID = np.arange(28, dtype=np.float32)[None, :, None]   # (1,28,1) 行坐标
C_GRID = np.arange(28, dtype=np.float32)[None, None, :]   # (1,1,28) 列坐标
CENTER = 13.5


# --------------------------------------------------------------------------
# ① 极性校正：border_mean > center_mean 说明是白底黑字 → 反相
# --------------------------------------------------------------------------
def polarity_fix(a):
    """a: (n,28,28) uint8 → (n,28,28) uint8"""
    n = a.shape[0]
    border = np.concatenate(
        [a[:, :2, :].reshape(n, -1), a[:, -2:, :].reshape(n, -1),
         a[:, :, :2].reshape(n, -1), a[:, :, -2:].reshape(n, -1)],
        axis=1,
    )
    border_mean = border.mean(axis=1)
    center_mean = a[:, 4:24, 4:24].reshape(n, -1).mean(axis=1)
    flip = border_mean > center_mean
    if not flip.any():
        return a
    out = a.copy()
    out[flip] = (255 - out[flip].astype(np.int16)).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# ② 二阶矩（用于去斜）
# --------------------------------------------------------------------------
def moments(x):
    """x: (n,28,28) float32 → (S, rbar, cbar, mu20, mu02, mu11)"""
    S = x.sum(axis=(1, 2))
    S_safe = np.maximum(S, 1e-8)
    Ir = x.sum(axis=2)          # (n,28) 每行的亮度之和
    Ic = x.sum(axis=1)          # (n,28) 每列的亮度之和
    rbar = (Ir * AR28).sum(axis=1) / S_safe
    cbar = (Ic * AR28).sum(axis=1) / S_safe
    rdev = AR28[None, :] - rbar[:, None]
    cdev = AR28[None, :] - cbar[:, None]
    mu20 = (Ir * rdev * rdev).sum(axis=1) / S_safe      # 关于行 r 的二阶矩
    mu02 = (Ic * cdev * cdev).sum(axis=1) / S_safe      # 关于列 c 的二阶矩
    inner = np.einsum("nrc,nc->nr", x, cdev)            # Σ_c I(r,c)(c-cbar)
    mu11 = (inner * rdev).sum(axis=1) / S_safe
    return S, rbar, cbar, mu20, mu02, mu11


# --------------------------------------------------------------------------
# ③ 去斜（deskew）：反向映射 + 一维双线性采样
# --------------------------------------------------------------------------
def _sample_1d(x, coord, axis):
    """沿指定轴做反向映射 + 双线性采样。

    x     : (n,28,28) float32
    coord : (n,28,28) float32，目标像素对应的「源坐标」
    axis  : 0=沿行(垂直剪切) / 1=沿列(水平剪切)
    越界一律置 0（视为背景）。
    """
    n = x.shape[0]
    xf = x.reshape(n, 784)
    if axis == 0:
        # 变动行坐标：flat = row*28 + col ⇒ 常量部分 = 列号，步长 28
        other = np.broadcast_to(np.arange(28, dtype=np.int64)[None, None, :], (n, 28, 28))
        stride = 28
    else:
        # 变动列坐标：flat = row*28 + col ⇒ 常量部分 = 行号*28，步长 1
        other = np.broadcast_to((np.arange(28, dtype=np.int64) * 28)[None, :, None], (n, 28, 28))
        stride = 1
    other = other.reshape(n, 784)

    base = np.floor(coord)
    frac = (coord - base).astype(np.float32)
    b0 = np.clip(base, 0, 27).astype(np.int64)
    b1 = np.clip(base + 1.0, 0, 27).astype(np.int64)
    i0 = (b0.reshape(n, 784) * stride + other)
    i1 = (b1.reshape(n, 784) * stride + other)
    v = ((1.0 - frac.reshape(n, 784)) * np.take_along_axis(xf, i0, axis=1)
         + frac.reshape(n, 784) * np.take_along_axis(xf, i1, axis=1))
    valid = (coord >= 0.0) & (coord <= 27.0)
    v = np.where(valid.reshape(n, 784), v, 0.0)
    return v.reshape(n, 28, 28).astype(np.float32)


def deskew(x, mode="vertical", alpha_clip=0.5):
    """x: (n,28,28) float32 → 同 shape。

    mode="vertical"（01 文档 §4.4 原样）：r' = r + α(c-13.5)，α = -mu11/mu02
    mode="horizontal"（LeCun / OpenCV 惯例）：c' = c + α(r-13.5)，α = -mu11/mu20
    两种写法都能把变换后的 mu11 消到 0，但几何含义不同 —— 差异列为 L1 消融项。
    """
    S, rbar, cbar, mu20, mu02, mu11 = moments(x)
    eps = 1e-6
    if mode == "vertical":
        denom = np.maximum(mu02, eps)
    elif mode == "horizontal":
        denom = np.maximum(mu20, eps)
    else:
        raise ValueError(mode)
    alpha = -mu11 / denom
    alpha = np.clip(alpha, -alpha_clip, alpha_clip)
    alpha[S <= 1e-6] = 0.0                       # 全黑图不处理

    if mode == "vertical":
        # 前向 r' = r + α(c-13.5) ⇒ 反向 r_src = r' - α(c-13.5)
        coord = R_GRID - alpha[:, None, None] * (C_GRID - CENTER)   # (n,28,28)
        return _sample_1d(x, coord, axis=0)
    else:
        coord = C_GRID - alpha[:, None, None] * (R_GRID - CENTER)   # (n,28,28)
        return _sample_1d(x, coord, axis=1)


# --------------------------------------------------------------------------
# ④ 质心居中：整数平移 + 零填充（禁止 np.roll，会环绕）
# --------------------------------------------------------------------------
def _shift_uniform(imgs, dr, dc):
    """整批同一个整数平移（用于增强）"""
    out = np.zeros_like(imgs)
    sr = slice(max(0, -dr), 28 - max(0, dr))
    tr = slice(max(0, dr), 28 - max(0, -dr))
    sc = slice(max(0, -dc), 28 - max(0, dc))
    tc = slice(max(0, dc), 28 - max(0, -dc))
    out[:, tr, tc] = imgs[:, sr, sc]
    return out


def center_by_centroid(x):
    """x: (n,28,28) float32 → 亮度质心整数平移到 (13.5, 13.5)"""
    S = x.sum(axis=(1, 2))
    S_safe = np.maximum(S, 1e-8)
    rbar = (x.sum(axis=2) * AR28).sum(axis=1) / S_safe
    cbar = (x.sum(axis=1) * AR28).sum(axis=1) / S_safe
    dr = np.rint(CENTER - rbar).astype(np.int32)
    dc = np.rint(CENTER - cbar).astype(np.int32)

    out = np.zeros_like(x)
    keys = dr.astype(np.int64) * 64 + (dc.astype(np.int64) + 32)
    uniq = np.unique(keys)
    for kk in uniq:
        m = keys == kk
        d = int(dr[m][0])
        c = int(dc[m][0])
        out[m] = _shift_uniform(x[m], d, c)
    return out


# --------------------------------------------------------------------------
# ⑤ Preprocessor：训练 / 推理唯一的入口
# --------------------------------------------------------------------------
class Preprocessor:
    def __init__(self, deskew_on=True, center_on=True, blur_on=False,
                 deskew_mode="vertical", alpha_clip=0.5, chunk=12000):
        self.deskew_on = deskew_on
        self.center_on = center_on
        self.blur_on = blur_on            # 文档默认 OFF，保留开关
        self.deskew_mode = deskew_mode
        self.alpha_clip = alpha_clip
        self.chunk = chunk

    def transform(self, imgs):
        """imgs: (n,28,28) uint8 → (n,28,28) float32（已极性/归一化/去斜/居中）"""
        imgs = np.asarray(imgs)
        assert imgs.ndim == 3 and imgs.shape[1:] == (28, 28), f"期望 (n,28,28)，实际 {imgs.shape}"
        n = imgs.shape[0]
        out = np.empty((n, 28, 28), dtype=np.float32)
        for s in range(0, n, self.chunk):
            a = imgs[s:s + self.chunk]
            a = polarity_fix(a)
            x = a.astype(np.float32) / 255.0
            if self.deskew_on:
                x = deskew(x, mode=self.deskew_mode, alpha_clip=self.alpha_clip)
            if self.center_on:
                x = center_by_centroid(x)
            if self.blur_on:
                x = separable_gauss3(x)
            out[s:s + self.chunk] = x
        return out

    def config(self):
        return dict(
            preprocessing_order="load(uint8,28,28)>polarity>/255>deskew>center>[blur]>reshape784>pca",
            deskew=self.deskew_on, center=self.center_on, blur=self.blur_on,
            deskew_mode=self.deskew_mode, alpha_clip=self.alpha_clip,
        )


def separable_gauss3(x):
    """3×3 可分离高斯（默认 OFF，仅保留实现）。"""
    k = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    tmp = (pad[:, :-2, 1:-1] * k[0] + pad[:, 1:-1, 1:-1] * k[1] + pad[:, 2:, 1:-1] * k[2])
    pad2 = np.pad(tmp, ((0, 0), (0, 0), (1, 1)), mode="constant")
    return (pad2[:, :, :-2] * k[0] + pad2[:, :, 1:-1] * k[1] + pad2[:, :, 2:] * k[2]).astype(np.float32)


# --------------------------------------------------------------------------
# ⑥ 自实现 PCA（协方差技巧 + eigh）
# --------------------------------------------------------------------------
class PCA:
    """先把 (m,784) 聚成 (784,784) 协方差再 eigh，比直接在 (48000,784) 上 svd 快 1~2 个量级。

    协方差用 float64 累加（X^T X 会把条件数平方），投影矩阵转回 float32。
    """

    def __init__(self, k=64):
        self.k = k
        self.mean = None
        self.W = None
        self.eigvals = None

    def fit_stream(self, chunk_iter, n_total):
        """chunk_iter 需要能被遍历两次（train.py 传入生成器工厂）。"""
        raise NotImplementedError

    def fit_two_pass(self, make_iter, n_total, chunk=12000):
        s = np.zeros(784, dtype=np.float64)
        for Xc in make_iter():
            s += Xc.astype(np.float64).sum(axis=0)
        self.mean = (s / n_total).astype(np.float32)

        C = np.zeros((784, 784), dtype=np.float64)
        for Xc in make_iter():
            Xd = Xc.astype(np.float64) - self.mean
            C += Xd.T @ Xd
        C /= max(n_total - 1, 1)

        w, V = np.linalg.eigh(C)                 # 特征值升序
        order = np.argsort(w)[::-1]
        self.W = np.ascontiguousarray(V[:, order[:self.k]].astype(np.float32))
        self.eigvals = w[order[:self.k]]
        self.eigvals_all = w[order]
        return self

    def transform(self, X):
        """X: (n,784) float32 → (n,k) float32"""
        return (X - self.mean) @ self.W

    def explained_var_ratio(self):
        tot = self.eigvals_all.sum()
        return float(self.eigvals.sum() / tot) if tot > 0 else float("nan")

    def save(self, path):
        np.savez(path, mean=self.mean, W=self.W,
                 eigvals=self.eigvals.astype(np.float64))

    @staticmethod
    def load(path):
        z = np.load(path)
        p = PCA(k=z["W"].shape[1])
        p.mean = z["mean"]
        p.W = np.ascontiguousarray(z["W"])
        p.eigvals = z["eigvals"]
        return p
