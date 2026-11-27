"""路线 05 / 方案 A 的模型：自实现多类线性 SVM（Pegasos + Crammer–Singer hinge）。

对应文档 `refs/expert_reports/05_feature_aug_solutions.md` §7.2（完整数学）：

决策函数
    f_c(z) = w_c^T z，W ∈ R^{10×k}，ŷ = argmax_c w_c^T z

损失（§7.2.2，明确写进报告）
    L(W) = (λ/2)·‖W‖_F²  +  (1/N) Σ_i max(0, Δ + max_{j≠y_i} w_j^T z_i − w_{y_i}^T z_i)
    Δ = 1（固定间隔；特征已 z-score + PCA + 逐样本 L2，Δ 不需要调）

次梯度（§7.2.3）
    j* = argmax_{j≠y_i} w_j^T z_i；viol_i = Δ + w_{j*}^T z_i − w_{y_i}^T z_i
    viol_i > 0 ⇒ ∂ℓ_i/∂w_{y_i} = −z_i，∂ℓ_i/∂w_{j*} = +z_i，其余行 0

更新（§7.2.4，Pegasos，Shalev-Shwartz et al. 2011）
    η_t = 1/(λ·t)
    W ← (1 − η_t λ)·W − η_t·G            （G = (1/|B|) Σ_{i∈B} ∂ℓ_i/∂W）
    W ← min(1, (1/√λ)/‖W‖_F)·W           （欧氏投影到半径 1/√λ 的球，Pegasos 的关键步）

**为什么不是"调库"**：`np.linalg.norm` / `argmax` 是基础算子；判别方向与分类边界全部由上面
三步手写产生，没有调用任何分类器和任何求解器（合规，文档 §1.2 判定表）。

代码来源说明（学术诚信）：Pegasos 算法来自 Shalev-Shwartz, Singer, Srebro & Cotter (2011),
*Pegasos: Primal Estimated sub-GrAdient SOlver for SVM*, Mathematical Programming 127(1), 3–30,
DOI 10.1007/s10107-010-0420-4；多类 hinge 来自 Crammer & Singer (2001)。均为**自行实现**。
依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import time

import numpy as np

from common import peak_mem_mb


class PegasosSVM:
    """多类线性 SVM（Pegasos）。凸问题、零初始化、无局部极小。"""

    def __init__(self, n_cls=10, lam=1e-4, epochs=20, batch=512, seed=20241005,
                 delta=1.0, schedule="pegasos", lr0=0.05, decay=0.85):
        self.n_cls = n_cls
        self.lam = float(lam)
        self.epochs = int(epochs)
        self.batch = int(batch)
        self.seed = int(seed)
        self.delta = float(delta)
        self.schedule = schedule          # "pegasos"（默认） / "fixed_decay"（文档 §7.2.4 的实用变体）
        self.lr0 = float(lr0)
        self.decay = float(decay)
        self.W = None
        self.history = []

    # ---------------- 基本量 ----------------
    def decision(self, Z):
        """Z: (N,k) → (N,C) 得分。"""
        return Z @ self.W.T

    def predict(self, Z, block=50000):
        """分块 argmax（240k 张图的 (N,10) 得分矩阵不必整体常驻）。"""
        N = Z.shape[0]
        out = np.empty(N, dtype=np.int64)
        for s in range(0, N, block):
            out[s:s + block] = np.argmax(Z[s:s + block] @ self.W.T, axis=1)
        return out

    def _margins(self, Z, y):
        """返回 (scores, viol, jstar)：viol = Δ + max_{j≠y} s_j − s_y。"""
        S = self.decision(Z)                                   # (N,C)
        rows = np.arange(Z.shape[0])
        sy = S[rows, y]
        S2 = S.copy()
        S2[rows, y] = -np.inf
        jstar = np.argmax(S2, axis=1)
        viol = self.delta + S2[rows, jstar] - sy
        return S, viol, jstar

    @staticmethod
    def hinge(viol):
        return np.maximum(viol, 0.0)

    def loss(self, Z, y, include_reg=True, block=20000):
        """L(W) 的平均每样本值（分块，避免一次性构造 (N,C) 大矩阵）。"""
        tot, n = 0.0, 0
        for s in range(0, Z.shape[0], block):
            Zb = Z[s:s + block]
            yb = y[s:s + block]
            _, viol, _ = self._margins(Zb, yb)
            tot += float(self.hinge(viol).sum())
            n += len(yb)
        val = tot / max(n, 1)
        if include_reg:
            val += 0.5 * self.lam * float(np.sum(self.W * self.W))
        return val

    def violation_rate(self, Z, y, block=20000):
        """间隔违例样本比例（文档 §7.6：这个指标比 loss 更直观，写进报告有说服力）。"""
        tot, n = 0, 0
        for s in range(0, Z.shape[0], block):
            Zb = Z[s:s + block]
            yb = y[s:s + block]
            _, viol, _ = self._margins(Zb, yb)
            tot += int((viol > 0).sum())
            n += len(yb)
        return tot / max(n, 1)

    # ---------------- 训练 ----------------
    def fit(self, Z, y, Zv=None, yv=None, curve=None, log=None, monitor="val_acc"):
        """Z: (N,k) float32；y: (N,) int64。

        每 epoch 末记录 train_loss / train_acc / val_loss / val_acc / 违例率 / 耗时 / 峰值内存，
        写进 `curve`（common.CurveLogger）。
        """
        N, k = Z.shape
        assert self.W is None or self.W.shape == (self.n_cls, k)
        self.W = np.zeros((self.n_cls, k), dtype=np.float64)     # §7.2.5：Pegasos 允许全零初始化
        rng = np.random.default_rng(self.seed)
        t = 0
        best = dict(val_acc=-1.0, epoch=-1, W=None)
        self.history = []

        for ep in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = rng.permutation(N)
            run_loss, seen = 0.0, 0
            for s in range(0, N, self.batch):
                idx = perm[s:s + self.batch]
                Zb = Z[idx]
                yb = y[idx].astype(np.int64)
                t += 1
                B = len(idx)
                _, viol, jstar = self._margins(Zb, yb)
                m = viol > 0
                G = np.zeros_like(self.W)
                if m.any():
                    rows = np.arange(B)
                    np.add.at(G, jstar[m], Zb[m].astype(np.float64))
                    np.add.at(G, yb[m], -Zb[m].astype(np.float64))
                    G /= float(B)
                if self.schedule == "pegasos":
                    eta = 1.0 / (self.lam * t)
                else:                                   # 固定步长 ×0.85/epoch（文档实用变体）
                    eta = self.lr0 * (self.decay ** (ep - 1))
                self.W = (1.0 - eta * self.lam) * self.W - eta * G
                # 投影到半径 1/√λ 的球
                nrm = np.linalg.norm(self.W)
                cap = 1.0 / np.sqrt(self.lam)
                if nrm > cap:
                    self.W = self.W * (cap / nrm)
                run_loss += float(self.hinge(viol).sum())
                seen += B

            train_loss = run_loss / max(seen, 1) + 0.5 * self.lam * float(np.sum(self.W * self.W))
            # train_acc 用**全量**训练集（记录纪律 4.13：train−val gap 的符号是免费的失败模式判据，
            # 用子集估会引入额外噪声；线性模型一次 matmul 只有 0.2 s，不必省）
            train_acc = float(np.mean(self.predict(Z) == y))
            row = dict(epoch=ep, lr=(1.0 / (self.lam * t)) if self.schedule == "pegasos"
                       else self.lr0 * (self.decay ** (ep - 1)),
                       train_loss=train_loss, train_acc=train_acc,
                       n_train_seen=int(t * self.batch),
                       epoch_sec=time.perf_counter() - t0,
                       peak_mem_mb=peak_mem_mb())
            if Zv is not None:
                vl = self.loss(Zv, yv)
                pv = self.predict(Zv)
                va = float(np.mean(pv == yv))
                row.update(val_loss=vl, val_acc=va, val_err=int((pv != yv).sum()),
                           val_viol_rate=self.violation_rate(Zv, yv))
                if va > best["val_acc"]:
                    best = dict(val_acc=va, epoch=ep, W=self.W.copy(),
                                val_err=int((pv != yv).sum()), pred=pv.copy())
            self.history.append(row)
            if curve is not None:
                curve.log(**row)
            if log is not None:
                log(f"ep{ep:>3} train_loss={train_loss:.6f} train_acc={train_acc:.6f} "
                    f"val_loss={row.get('val_loss', float('nan')):.6f} "
                    f"val_acc={row.get('val_acc', float('nan')):.6f} "
                    f"val_err={row.get('val_err', -1)} "
                    f"viol={row.get('val_viol_rate', float('nan')):.4f} "
                    f"|W|={np.linalg.norm(self.W):.3f} {row['epoch_sec']:.1f}s")
        self.best = best
        return self

    # ---------------- 序列化 ----------------
    def save(self, path):
        np.savez(path, W=self.W, lam=np.float64(self.lam), delta=np.float64(self.delta),
                 epochs=np.int64(self.epochs), batch=np.int64(self.batch),
                 seed=np.int64(self.seed), schedule=np.array(self.schedule))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        m = cls(lam=float(z["lam"]), delta=float(z["delta"]), epochs=int(z["epochs"]),
                batch=int(z["batch"]), seed=int(z["seed"]),
                schedule=str(z["schedule"]) if z["schedule"].ndim == 0 else str(z["schedule"].item()))
        m.W = z["W"]
        return m
