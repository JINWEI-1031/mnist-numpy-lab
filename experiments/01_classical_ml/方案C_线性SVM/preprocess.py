"""方案 C（线性 SVM）的预处理流水线 —— 01 文档 §6.4（与方案 B 一致）/ §5.4 / §5.6。

★ §6.4：预处理 / 特征工程 / 增强三者与方案 B **完全一致**，直接复用；
唯一差异是文档点名"SVM 对是否标准化比 Softmax 更敏感，标准化在本方案里必须做"，
故 L0 的 `--std_mode` 默认取 per_pixel（不跟随方案 B 定档的 none）。

预处理链（与文档 §5.4 一致，顺序固定）：
    读图(uint8,28,28) → 极性校正 → /255 → [仅 TRAIN：×2 整数平移增强]
    → 逐像素标准化(mu/sigma 由 TRAIN 拟合，sigma 下界 clamp 0.1) → reshape(784)

与方案 A 的三点关键差异（文档点名）：
    ④ 逐像素标准化 —— 线性模型对输入尺度敏感，能把损失面变圆、加快 Adam 收敛；
    ⑤′ 去斜 —— 默认**不做**（§5.4：线性模型的瓶颈是超平面切不开形变，去斜只能部分缓解）；
    §5.5 PCA —— 默认**不做**（线性模型不存在距离高维退化，降维只换速度不涨点）。

增强：纯整数平移 ±2 px（§5.6 默认种类，旋转/缩放标注为「可选」，L0 不做），
在 uint8 域整数搬移（等价于在 [0,1] 域平移，因为 /255 是线性缩放）。
"""

import numpy as np

AR28 = np.arange(28, dtype=np.float32)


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
# ② 整数平移（零填充，禁止 np.roll —— 会环绕）
# --------------------------------------------------------------------------
def shift_uniform(imgs, dr, dc):
    """整批同一个整数平移。imgs: (n,28,28) → 同 shape，移出部分置 0。"""
    out = np.zeros_like(imgs)
    sr = slice(max(0, -dr), 28 - max(0, dr))
    tr = slice(max(0, dr), 28 - max(0, -dr))
    sc = slice(max(0, -dc), 28 - max(0, dc))
    tc = slice(max(0, dc), 28 - max(0, -dc))
    out[:, tr, tc] = imgs[:, sr, sc]
    return out


def make_augmented(X_u8, aug_factor, rng, shift_range=2):
    """TRAIN 增强：原图 + (aug_factor-1) 张随机整数平移副本。

    文档 §5.6：每张副本独立采样 (Δr, Δc)，平移 ±2 px，整数搬移。
    返回 (n*aug_factor, 28, 28) uint8，顺序为 [原图, 副本1, 副本2, ...]。
    """
    if aug_factor < 1:
        raise ValueError(aug_factor)
    n = X_u8.shape[0]
    parts = [X_u8]
    for _ in range(aug_factor - 1):
        dr = rng.integers(-shift_range, shift_range + 1, size=n)
        dc = rng.integers(-shift_range, shift_range + 1, size=n)
        out = np.zeros_like(X_u8)
        # 按 (dr,dc) 分组批量搬移，避免逐张 Python 循环
        keys = dr.astype(np.int64) * 64 + (dc.astype(np.int64) + 32)
        for kk in np.unique(keys):
            m = keys == kk
            d = int(dr[m][0])
            c = int(dc[m][0])
            out[m] = shift_uniform(X_u8[m], d, c)
        parts.append(out)
    return np.concatenate(parts, axis=0)


# --------------------------------------------------------------------------
# ③ 逐像素标准化器（mu / sigma 只在 TRAIN 上拟合，随模型持久化）
# --------------------------------------------------------------------------
class Standardizer:
    """mode: 'per_pixel'（文档默认） / 'global'（标量） / 'none'（仅 /255）。

    sigma 下界 clamp 到 `sigma_floor`（文档 §5.4：背景像素 σ≈0，不 clamp 会放大噪声）。
    """

    def __init__(self, mode="per_pixel", sigma_floor=0.1):
        self.mode = mode
        self.sigma_floor = float(sigma_floor)
        self.mu = None
        self.sigma = None

    def fit_u8(self, X_u8, chunk=12000):
        """X_u8: (n,28,28) 或 (n,784) uint8。单遍累加 sum / sumsq（float64）。"""
        X = X_u8.reshape(X_u8.shape[0], 784)
        n = X.shape[0]
        s = np.zeros(784, dtype=np.float64)
        sq = np.zeros(784, dtype=np.float64)
        for i in range(0, n, chunk):
            xb = X[i:i + chunk].astype(np.float32) / 255.0
            xd = xb.astype(np.float64)
            s += xd.sum(axis=0)
            sq += (xd * xd).sum(axis=0)
        mu = s / n
        var = np.maximum(sq / n - mu * mu, 0.0)
        if self.mode == "per_pixel":
            self.mu = mu.astype(np.float32)
            self.sigma = np.maximum(np.sqrt(var), self.sigma_floor).astype(np.float32)
        elif self.mode == "global":
            g_mu = float(mu.mean())
            g_var = float(var.mean() + ((mu - g_mu) ** 2).mean())
            self.mu = np.float32(g_mu)
            self.sigma = np.float32(max(np.sqrt(max(g_var, 0.0)), self.sigma_floor))
        else:  # none
            self.mu = np.zeros(784, dtype=np.float32)
            self.sigma = np.ones(784, dtype=np.float32)
        return self

    def transform(self, x01):
        """x01: (n,784) float32，已 /255 → 标准化后的 (n,784) float32"""
        return ((x01 - self.mu) / (self.sigma + 1e-8)).astype(np.float32)

    def save(self, path):
        np.savez(path, mu=self.mu, sigma=self.sigma, mode=np.array(self.mode),
                 sigma_floor=np.float64(self.sigma_floor))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=True)
        st = Standardizer(mode=str(z["mode"]), sigma_floor=float(z["sigma_floor"]))
        st.mu = z["mu"]
        st.sigma = z["sigma"]
        return st


# --------------------------------------------------------------------------
# ④ Preprocessor：VAL / 推理唯一入口（训练侧按 batch 走同一 transform）
# --------------------------------------------------------------------------
class Preprocessor:
    """uint8 (n,28,28) → 标准化后的 (n,784) float32。训练与推理共用，杜绝手写两遍。"""

    def __init__(self, standardizer, chunk=12000):
        self.std = standardizer
        self.chunk = chunk

    def transform(self, imgs):
        imgs = np.asarray(imgs)
        assert imgs.ndim == 3 and imgs.shape[1:] == (28, 28), f"期望 (n,28,28)，实际 {imgs.shape}"
        n = imgs.shape[0]
        out = np.empty((n, 784), dtype=np.float32)
        for s in range(0, n, self.chunk):
            a = polarity_fix(imgs[s:s + self.chunk])
            x01 = a.astype(np.float32).reshape(-1, 784) / 255.0
            out[s:s + self.chunk] = self.std.transform(x01)
        return out

    def transform_u8_flat(self, X_u8_flat):
        """已展平的 uint8 (n,784)（训练侧，按 batch 调用）→ 标准化 float32"""
        x01 = X_u8_flat.astype(np.float32) / 255.0
        return self.std.transform(x01)

    def config(self):
        return dict(
            preprocessing_order="load(uint8,28,28)>polarity>/255>[train:aug]>standardize>reshape784",
            standardize_mode=self.std.mode,
            sigma_floor=self.std.sigma_floor,
            deskew=False, pca=False, whitening=False,
        )
