"""方案 B —— Softmax 多项逻辑回归（自实现损失 / 梯度 / Adam）。

对应 01 文档 §5.2（数学）、§5.3（NumPy 实现路径）：
    z = W^T x + b,  p = softmax(z)
    J = -mean(log p[y]) + (λ/2)||W||_F^2          ← 多项分布的负对数似然（GLM 规范链接）
    ∂J/∂z = (P - Y)/n,  ∂J/∂W = X^T ∂J/∂z + λW,  ∂J/∂b = 1^T ∂J/∂z
    更新：自实现 Adam（或 Momentum SGD 对照），**不使用任何库优化器、不使用自动微分**。

数值稳定：softmax 前减 max（exp 溢出防线）；log 加 1e-12（防 log(0)）。
"""

import time

import numpy as np


class SoftmaxRegression:
    def __init__(self, n_features, n_classes=10, l2=1e-4, seed=20241005):
        rng = np.random.default_rng(seed)
        self.n_features = n_features
        self.n_classes = n_classes
        self.l2 = float(l2)
        self.W = (0.01 * rng.standard_normal((n_features, n_classes))).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        # Adam 一阶/二阶动量
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0

    # ---------------------------------------------------------------- 前向
    def logits(self, X):
        """X: (n,d) → (n,K)"""
        return X @ self.W + self.b

    def predict(self, X, chunk=20000):
        n = X.shape[0]
        out = np.empty(n, dtype=np.int64)
        for s in range(0, n, chunk):
            out[s:s + chunk] = np.argmax(self.logits(X[s:s + chunk]), axis=1)
        return out

    def loss_and_grad(self, Xb, yb):
        """返回 (loss, dW, db)。dtype 跟随输入（float32 训练 / float64 梯度检查）。"""
        n = len(yb)
        Z = Xb @ self.W + self.b                          # (n, K)
        Z = Z - Z.max(axis=1, keepdims=True)              # ★ exp 溢出防线
        E = np.exp(Z)
        P = E / E.sum(axis=1, keepdims=True)
        loss = -np.log(P[np.arange(n), yb] + 1e-12).mean() + 0.5 * self.l2 * np.sum(self.W * self.W)
        dZ = P.copy()
        dZ[np.arange(n), yb] -= 1.0
        dZ /= n
        dW = Xb.T @ dZ + self.l2 * self.W
        db = dZ.sum(axis=0)
        return loss, dW, db

    def loss_only(self, X, y, chunk=20000):
        """整集损失（含 L2），用于 val_loss 曲线。"""
        tot = 0.0
        n = X.shape[0]
        for s in range(0, n, chunk):
            Xb, yb = X[s:s + chunk], y[s:s + chunk]
            nb = len(yb)
            Z = Xb @ self.W + self.b
            Z = Z - Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            P = E / E.sum(axis=1, keepdims=True)
            tot += -np.log(P[np.arange(nb), yb] + 1e-12).sum()
        return tot / n + 0.5 * self.l2 * np.sum(self.W * self.W)

    # ---------------------------------------------------------------- 更新
    def adam_step(self, dW, db, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        t = self.t
        self.mW = beta1 * self.mW + (1 - beta1) * dW
        self.vW = beta2 * self.vW + (1 - beta2) * (dW * dW)
        self.mb = beta1 * self.mb + (1 - beta1) * db
        self.vb = beta2 * self.vb + (1 - beta2) * (db * db)
        mW_hat = self.mW / (1 - beta1 ** t)
        vW_hat = self.vW / (1 - beta2 ** t)
        mb_hat = self.mb / (1 - beta1 ** t)
        vb_hat = self.vb / (1 - beta2 ** t)
        self.W = self.W - lr * (mW_hat / (np.sqrt(vW_hat) + eps))
        self.b = self.b - lr * (mb_hat / (np.sqrt(vb_hat) + eps))

    def momentum_step(self, dW, db, lr, mu=0.9):
        """对照优化器（文档 §5.7 网格）：v ← μv - η∇J, θ ← θ + v"""
        self.t += 1
        if not hasattr(self, "vel_W"):
            self.vel_W = np.zeros_like(self.W)
            self.vel_b = np.zeros_like(self.b)
        self.vel_W = mu * self.vel_W - lr * dW
        self.vel_b = mu * self.vel_b - lr * db
        self.W = self.W + self.vel_W
        self.b = self.b + self.vel_b

    # ---------------------------------------------------------------- 训练
    def fit(self, Xtr_u8, ytr, prep, Xva, yva,
            lr=3e-3, epochs=60, batch_size=256, patience=5,
            optimizer="adam", seed=20241005, log=print):
        """Xtr_u8: (n,784) uint8（增强后，含原图）；prep: Preprocessor（按 batch 标准化）。

        每个 epoch 末在 VAL 上算 loss / acc；监视 val_acc 做早停（patience），
        并保存**最佳** W,b（早停后回滚到最佳）。返回 history 字典。
        """
        n = Xtr_u8.shape[0]
        rng = np.random.default_rng(seed)
        hist = dict(epoch=[], train_loss=[], val_loss=[], train_acc=[], val_acc=[], epoch_sec=[])
        best = dict(acc=-1.0, epoch=0, W=None, b=None)
        bad = 0
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            perm = rng.permutation(n)
            run_loss, run_correct = 0.0, 0
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                Xb = prep.transform_u8_flat(Xtr_u8[idx])
                yb = ytr[idx]
                run_correct += int(np.count_nonzero(self.predict(Xb) == yb))
                loss, dW, db = self.loss_and_grad(Xb, yb)
                if optimizer == "adam":
                    self.adam_step(dW, db, lr)
                elif optimizer == "momentum":
                    self.momentum_step(dW, db, lr)
                else:
                    raise ValueError(optimizer)
                run_loss += float(loss) * len(idx)
            ep_sec = time.perf_counter() - t0

            val_loss = float(self.loss_only(Xva, yva))
            val_acc = float(np.mean(self.predict(Xva) == yva))
            hist["epoch"].append(ep)
            hist["train_loss"].append(run_loss / n)
            hist["val_loss"].append(val_loss)
            hist["train_acc"].append(run_correct / n)
            hist["val_acc"].append(val_acc)
            hist["epoch_sec"].append(ep_sec)
            log(f"epoch {ep:3d}/{epochs}  train_loss={run_loss / n:.4f} train_acc={run_correct / n:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  ({ep_sec:.1f}s)")

            if val_acc > best["acc"] + 1e-12:
                best = dict(acc=val_acc, epoch=ep, W=self.W.copy(), b=self.b.copy())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    log(f"早停触发：连续 {patience} 个 epoch 未刷新 val_acc（最佳 epoch={best['epoch']}）")
                    break

        # 回滚到最佳参数
        self.W, self.b = best["W"], best["b"]
        hist["best_epoch"] = best["epoch"]
        return hist

    # ---------------------------------------------------------------- 持久化
    def save(self, path):
        np.savez(path, W=self.W, b=self.b, l2=np.float64(self.l2))

    @staticmethod
    def load(path):
        z = np.load(path)
        m = SoftmaxRegression(n_features=z["W"].shape[0], n_classes=z["W"].shape[1],
                              l2=float(z["l2"]))
        m.W = z["W"]
        m.b = z["b"]
        return m


# --------------------------------------------------------------------------
# 梯度数值检查（文档 §5.3：20 样本小 batch、随机抽 20 个参数位置、float64、ε=1e-5）
# --------------------------------------------------------------------------
def grad_check(model, X, y, seed=0, n_sample=20, n_probe=20, eps=1e-5, tol=1e-6):
    """中心差分 vs 解析梯度。有限差分只用于**正确性断言**，不是自动微分（合规）。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(n_sample, X.shape[0]), replace=False)
    Xb = X[idx].astype(np.float64)
    yb = np.asarray(y)[idx].astype(np.int64)

    m64 = SoftmaxRegression(model.n_features, model.n_classes, l2=model.l2, seed=seed)
    m64.W = model.W.astype(np.float64)
    m64.b = model.b.astype(np.float64)

    _, dW, db = m64.loss_and_grad(Xb, yb)

    def rel(g_num, g_ana):
        return abs(g_num - g_ana) / max(1.0, abs(g_num) + abs(g_ana))

    rows_W, rows_b = [], []
    flat_n = model.n_features * model.n_classes
    probes = rng.choice(flat_n, size=min(n_probe, flat_n), replace=False)
    for p in probes:
        i, j = divmod(int(p), model.n_classes)
        w0 = m64.W[i, j]
        m64.W[i, j] = w0 + eps
        lp = m64.loss_and_grad(Xb, yb)[0]
        m64.W[i, j] = w0 - eps
        lm = m64.loss_and_grad(Xb, yb)[0]
        m64.W[i, j] = w0
        g_num = float((lp - lm) / (2 * eps))
        rows_W.append((i, j, g_num, float(dW[i, j]), rel(g_num, float(dW[i, j]))))

    for j in rng.choice(model.n_classes, size=min(5, model.n_classes), replace=False):
        j = int(j)
        b0 = m64.b[j]
        m64.b[j] = b0 + eps
        lp = m64.loss_and_grad(Xb, yb)[0]
        m64.b[j] = b0 - eps
        lm = m64.loss_and_grad(Xb, yb)[0]
        m64.b[j] = b0
        g_num = float((lp - lm) / (2 * eps))
        rows_b.append((j, g_num, float(db[j]), rel(g_num, float(db[j]))))

    rel_W = np.array([r[4] for r in rows_W])
    rel_b = np.array([r[3] for r in rows_b])
    return dict(
        n_sample=len(idx), n_probe_W=len(rows_W), n_probe_b=len(rows_b), eps=eps, tol=tol,
        max_rel_W=float(rel_W.max()), mean_rel_W=float(rel_W.mean()),
        max_rel_b=float(rel_b.max()), mean_rel_b=float(rel_b.mean()),
        passed=bool(rel_W.max() < tol and rel_b.max() < tol),
        rows_W=rows_W, rows_b=rows_b,
    )
