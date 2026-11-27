"""路线 05 / 方案 A 的「有状态」特征后处理：z-score → PCA → 逐样本 L2 归一化。

对应文档 §5.8（拼接与标准化）+ §5.7.1（PCA）：

    1. **逐特征 z-score**：mean / std **只在训练集（含其增强样本）上拟合**（文档 §1.3 合规清单
       第 4 条；验证集 / 测试集只做 transform）。
    2. **PCA**：文档 §5.7.1 写的是 `np.linalg.svd(Xc)`。本实现改用
       **协方差矩阵特征分解** —— 数学上与经济型 SVD 完全等价（主成分 = 协方差矩阵的特征向量），
       但把 O(N·D²) 的 SVD 换成一次 GEMM + 一次 515×515 的 `eigh`：
       240k×515 的 SVD 在本机上要数分钟，协方差法只要十几秒。
       累计解释方差曲线照样能画（特征值直接给出），§5.7.1 "选解释 95% 方差的 k" 这一条不受影响。
    3. **逐样本 L2 归一化**（文档 §5.8 第 3 条，方案 A 采用）：把每条样本缩到单位球，
       对线性 SVM + hinge 有轻微稳定作用。

**这三个东西全都是"预处理参数"，必须随模型一起落盘**（文档 §4.6 清单：这是作业
"保存最终模型及预测所需的预处理参数"这一条的天然加分点）。`save()` / `load()` 即为此。

依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import numpy as np


class Standardizer:
    """逐特征 z-score。σ 加 1e-8 防除零（文档 §5.8）。"""

    def __init__(self, eps=1e-8):
        self.mean = None
        self.std = None
        self.eps = eps
        self.D = None

    def fit(self, X, block=20000):
        """X: (N,D)（可以是 memmap）。流式累加，不要求整体进内存。"""
        N, D = X.shape
        self.D = D
        s = np.zeros(D, dtype=np.float64)
        s2 = np.zeros(D, dtype=np.float64)
        for i in range(0, N, block):
            b = np.asarray(X[i:i + block], dtype=np.float64)
            s += b.sum(axis=0)
            s2 += (b * b).sum(axis=0)
        self.mean = (s / N).astype(np.float32)
        var = s2 / N - (s / N) ** 2
        self.std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
        return self

    def transform(self, X, block=20000, out=None):
        N = X.shape[0]
        if out is None:
            out = np.empty((N, self.D), dtype=np.float32)
        for i in range(0, N, block):
            b = np.asarray(X[i:i + block], dtype=np.float32)
            out[i:i + block] = (b - self.mean) / (self.std + self.eps)
        return out


class PCA:
    """协方差法 PCA（与 np.linalg.svd 的 economy 模式等价，见模块 docstring）。"""

    def __init__(self, k=200):
        self.k = int(k)
        self.components = None        # (k, D)
        self.mean_ = None             # PCA 的均值（输入已 z-score ⇒ 理论为 0，仍显式保留）
        self.eigvals = None           # (D,) 降序
        self.evr = None               # 累计解释方差比（报告用）

    def fit(self, X, block=20000):
        """X: (N,D) 已 z-score。"""
        N, D = X.shape
        assert self.k <= D, f"k={self.k} > D={D}"
        s = np.zeros(D, dtype=np.float64)
        C = np.zeros((D, D), dtype=np.float64)
        for i in range(0, N, block):
            b = np.asarray(X[i:i + block], dtype=np.float64)
            s += b.sum(axis=0)
            C += b.T @ b
        mu = s / N
        C = C / max(N - 1, 1) - np.outer(mu, mu) * (N / max(N - 1, 1))
        self.mean_ = mu.astype(np.float32)
        w, V = np.linalg.eigh(C)                 # 升序
        order = np.argsort(w)[::-1]
        self.eigvals = w[order]
        V = V[:, order].T                        # (D,D) 行 = 主成分（降序）
        self.components = V[:self.k].astype(np.float32)
        tot = float(self.eigvals.sum())
        self.evr = (np.cumsum(self.eigvals) / tot).astype(np.float64) if tot > 0 else None
        return self

    def k_for_var(self, frac=0.95):
        """达到 frac 解释方差所需的最小 k（仅用于报告，不用于定档 —— 文档 §7.4 明令 k 固定写死）。"""
        if self.evr is None:
            return None
        return int(np.searchsorted(self.evr, frac) + 1)

    def transform(self, X, block=20000, out=None):
        N = X.shape[0]
        if out is None:
            out = np.empty((N, self.k), dtype=np.float32)
        for i in range(0, N, block):
            b = np.asarray(X[i:i + block], dtype=np.float32)
            out[i:i + block] = (b - self.mean_) @ self.components.T
        return out


class FeaturePipeline:
    """z-score →（可选 PCA-k）→ 逐样本 L2。

    `pca=False` 用于 §10.1 特征消融阶梯的第 4–7 行（"换 HOG / 加投影 / 加 zoning / 加矩"
    都在**不降维**的空间里比较，PCA 是第 8 行才加的那一项）。
    """

    def __init__(self, k=200, l2=True, pca=True):
        self.scaler = Standardizer()
        self.pca = PCA(k) if pca else None
        self.l2 = bool(l2)

    def fit(self, X, block=20000):
        self.scaler.fit(X, block=block)
        if self.pca is not None:
            Xs = self.scaler.transform(X, block=block)
            self.pca.fit(Xs, block=block)
            del Xs
        return self

    def transform(self, X, block=20000, out=None):
        Z = self.scaler.transform(X, block=block, out=None if self.pca is not None else out)
        if self.pca is not None:
            Z = self.pca.transform(Z, block=block, out=out)
        if self.l2:
            nrm = np.linalg.norm(Z, axis=1, keepdims=True)
            Z /= np.maximum(nrm, 1e-6)
        return Z

    def save(self, path):
        kw = dict(scaler_mean=self.scaler.mean, scaler_std=self.scaler.std,
                  k=np.int64(self.pca.k if self.pca is not None else -1),
                  l2=np.int64(1 if self.l2 else 0))
        if self.pca is not None:
            kw.update(pca_components=self.pca.components, pca_mean=self.pca.mean_,
                      pca_eigvals=self.pca.eigvals, pca_evr=self.pca.evr)
        np.savez(path, **kw)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        k = int(z["k"])
        m = cls(k=max(k, 1), l2=bool(int(z["l2"])), pca=(k >= 0))
        m.scaler.mean = z["scaler_mean"]
        m.scaler.std = z["scaler_std"]
        m.scaler.D = m.scaler.mean.shape[0]
        if k >= 0:
            m.pca.components = z["pca_components"]
            m.pca.mean_ = z["pca_mean"]
            m.pca.eigvals = z["pca_eigvals"]
            m.pca.evr = z["pca_evr"] if "pca_evr" in z.files else None
        return m
