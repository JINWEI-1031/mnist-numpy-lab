"""路线 02 / 方案 A 的预处理流水线 —— 02 文档 §3.4（与方案 B 完全相同的冻结管线）。

本文件从 `experiments/02_mlp/方案B_Shallow-Plain/preprocess.py` **原样复制**（逐字一致），
02 文档 §3.4 与 §4.3 给出的是同一条六步冻结管线，两方案必须共用，否则 A/B 消融不可归因。

顺序（文档原样，⑥ 步固定）：
    ① 读图 → convert('L')
    ② np.asarray(float32)，断言 (28,28)
    ③ 极性校正：边框 2px 均值 vs 中心 20×20 均值，反色
    ④ /255
    ⑤ (x - mu_train)/(std_train + 1e-8)      # **全局标量**，只由 TRAIN 拟合
    ⑥ C-order reshape(-1) → (784,)

明确不做（§4.3 / §4.4 / §4.5）：deskew、质心居中、数据增强、PCA、白化。
与路线 01 的差异：路线 01 用 **逐像素** 标准化（线性模型受益），本路线按文档用 **全局标量**
（MLP 隐藏层自己做尺度适应）。两者共用同一份极性校正规则与同一个 train-only 拟合口径。

代码来源：`experiments/01_classical_ml/方案B_Softmax/preprocess.py` 的
polarity_fix / Standardizer 原样复用（同项目内已有实现，非外部代码）。
"""

import numpy as np


# --------------------------------------------------------------------------
# ③ 极性校正：border_mean > center_mean 说明是白底黑字 → 反相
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
# ⑤ 标准化器（mu / std 只在 TRAIN 上拟合，随模型持久化）
# --------------------------------------------------------------------------
class Standardizer:
    """mode: 'global'（02 文档默认，全局标量）/ 'per_pixel'（路线 01 口径，仅对照）/ 'none'。"""

    def __init__(self, mode="global", sigma_floor=0.1):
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
            xd = (X[i:i + chunk].astype(np.float32) / 255.0).astype(np.float64)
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
        z = np.load(path, allow_pickle=False)
        st = Standardizer(mode=str(z["mode"]), sigma_floor=float(z["sigma_floor"]))
        st.mu = z["mu"]
        st.sigma = z["sigma"]
        return st


# --------------------------------------------------------------------------
# Preprocessor：TRAIN / VAL / 推理唯一入口（杜绝手写两遍）
# --------------------------------------------------------------------------
class Preprocessor:
    """uint8 (n,28,28) → 标准化后的 (n,784) float32。训练与推理共用。"""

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
        """已展平的 uint8 (n,784) → 标准化 float32"""
        return self.std.transform(X_u8_flat.astype(np.float32) / 255.0)

    def config(self):
        return dict(
            preprocessing_order="load(uint8,28,28)>polarity>/255>standardize(global)>reshape784",
            standardize_mode=self.std.mode,
            sigma_floor=self.std.sigma_floor,
            deskew=False, centering=False, augmentation=False, pca=False, whitening=False,
        )
