"""自实现距离加权 kNN（方案 A 的模型本体）。

- 距离：平方欧氏，Gram / norm trick d² = ||x||² + ||c||² - 2 xᵀc（避免 10k×N 次开方）
- 检索：分块 Gram + np.argpartition（O(N) 而非 argsort 的 O(N log N)），块大小随 N_p 自适应
- 投票：Dudani (1976) 线性权重 w = (d_k² - d_i²) / (d_k² - d_1²)，d_k = d_1 时 w = 1
- 平局：原型顺序固定为原始索引升序 + np.argmax 取标签编号小者 ⇒ 结果完全确定

不使用 KNeighborsClassifier / KDTree / BallTree / cdist / euclidean_distances（01 文档 §1.3）。
"""

import numpy as np


def _weights_of(d2, weights, eps=1e-12):
    """d2: (b,k) float32 平方距离（已升序） → (b,k) 权重"""
    if weights == "uniform":
        return np.ones_like(d2)
    d1 = d2[:, :1]
    dk = d2[:, -1:]
    if weights == "linear":                       # Dudani 线性权重
        denom = dk - d1
        w = np.where(denom > eps, (dk - d2) / np.maximum(denom, eps), 1.0)
        return w.astype(np.float32)
    if weights == "inverse":                      # 1/(d+eps)，文档备选
        return (1.0 / (np.sqrt(np.maximum(d2, 0.0)) + eps)).astype(np.float32)
    raise ValueError(weights)


class KNNClassifier:
    def __init__(self, k=5, weights="linear", tie_break="smallest_label"):
        self.k = k
        self.weights = weights
        self.tie_break = tie_break

    def fit(self, X_proto, y_proto):
        self.X = np.ascontiguousarray(X_proto, dtype=np.float32)
        self.XT = np.ascontiguousarray(self.X.T)             # (d, N) 必须 contiguous
        self.c_sq = np.einsum("ij,ij->i", self.X, self.X)    # (N,)
        self.y = np.asarray(y_proto, dtype=np.int8)
        self.n = self.X.shape[0]
        return self

    def _batch_size(self):
        # 01 文档 §4.3(b)：B = max(32, min(1024, floor(64e6 / N) / 32 * 32))
        return max(32, min(1024, (64_000_000 // max(self.n, 1)) // 32 * 32))

    def predict(self, X, batch_size=None, return_scores=False):
        X = np.asarray(X, dtype=np.float32)
        B = batch_size or self._batch_size()
        n = X.shape[0]
        out = np.empty(n, dtype=np.int64)
        scores_all = np.empty((n, 10), dtype=np.float32) if return_scores else None
        for s in range(0, n, B):
            Xb = np.ascontiguousarray(X[s:s + B])
            b = Xb.shape[0]
            x_sq = np.einsum("ij,ij->i", Xb, Xb)
            G = Xb @ self.XT                                  # 全部算力在这一行 sgemm
            D2 = x_sq[:, None] + self.c_sq[None, :] - 2.0 * G
            np.maximum(D2, 0.0, out=D2)
            idx = np.argpartition(D2, self.k - 1, axis=1)[:, :self.k]
            d_k = np.take_along_axis(D2, idx, axis=1)
            # argpartition 不保证块内有序，投票前先按距离升序排好（Dudani 权重需要 d1/dk）
            order = np.argsort(d_k, axis=1)
            d_k = np.take_along_axis(d_k, order, axis=1)
            idx = np.take_along_axis(idx, order, axis=1)

            lab = self.y[idx].astype(np.int64)                # (b,k)
            w = _weights_of(d_k, self.weights)                # (b,k)
            oh = np.zeros((b, self.k, 10), dtype=np.float32)
            oh[np.arange(b)[:, None], np.arange(self.k)[None, :], lab] = 1.0
            score = np.einsum("bk,bkc->bc", w, oh)
            if return_scores:
                scores_all[s:s + B] = score
            out[s:s + B] = np.argmax(score, axis=1)           # 平局取标签编号小者
        if return_scores:
            return out, scores_all
        return out

    def soft_risk(self, X, y, batch_size=None):
        """§2.4 曲线③：软化经验风险 R̂ = mean(1 - p̂_{y_i}(x_i))，p̂ 来自归一化加权投票。"""
        _, scores = self.predict(X, batch_size=batch_size, return_scores=True)
        tot = scores.sum(axis=1, keepdims=True)
        p = scores / np.maximum(tot, 1e-12)
        return float(np.mean(1.0 - p[np.arange(len(y)), np.asarray(y, dtype=np.int64)]))

    def save(self, path):
        np.savez(path,
                 X_proto=self.X,
                 y_proto=self.y,
                 proto_sq=self.c_sq.astype(np.float32))

    @staticmethod
    def load(path, k=5, weights="linear"):
        z = np.load(path)
        return KNNClassifier(k=k, weights=weights).fit(z["X_proto"], z["y_proto"])
