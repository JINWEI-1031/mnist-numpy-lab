"""方案 C —— 线性 SVM（多类 hinge 次梯度 + Pegasos 球投影）。

对应 01 文档 §6.2（数学）、§6.3（NumPy 实现路径）：

    z = W^T x + b
    (a) Weston–Watkins 多类 hinge（文档默认形式）
        L_i = Σ_{j≠y_i} max(0, z_j - z_{y_i} + Δ)
    (b) Crammer–Singer 形式（§6.5 网格可选项，只罚"得分最高的错误类"）
        L_i = max(0, max_{j≠y_i} z_j - z_{y_i} + Δ)
    J(W,b) = mean_i L_i + (λ/2)||W||_F^2        Δ 固定 1.0（§6.2(a)）
    次梯度（向量化）：M = max(0, Z - Z[:,y][:,None] + Δ)，M[:,y] = 0
        mask = (M > 0)；mask[range(n), y] = -mask.sum(axis=1)
        dW = X^T (mask/n) + λW,  db = mask.sum(axis=0)/n
    更新：① 固定 lr 的次梯度 SGD（§6.5 默认行 lr=1e-3）
          ② Pegasos：η_t = 1/(λ t)（§6.5 lr 行的"或"选项）
        + 球投影闭式（§6.2(d)）：w ← min(1, 1/(√λ·‖w‖)) · w，保证 ‖w‖ ≤ 1/√λ

合规：损失、次梯度、Pegasos 梯度步与投影闭式全部手写；
未使用 SVC / LinearSVC / cvxopt / scipy.optimize，未使用任何自动微分。
有限差分只作为**正确性断言**（grad_check），不参与训练。
"""

import time

import numpy as np


class LinearSVM:
    def __init__(self, n_features, n_classes=10, lam=1e-4, seed=20241005):
        rng = np.random.default_rng(seed)
        self.n_features = n_features
        self.n_classes = n_classes
        self.lam = float(lam)
        self.W = (0.01 * rng.standard_normal((n_features, n_classes))).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        self.t = 0                      # Pegasos 步计数（跨 epoch 连续）
        self.n_proj_active = 0          # 球投影真正生效的步数（诊断用）

    # ---------------------------------------------------------------- 前向
    def logits(self, X):
        """X: (n,d) → (n,K)"""
        return X @ self.W + self.b

    def predict(self, X, chunk=20000):
        n = X.shape[0]
        out = np.empty(n, dtype=np.int64)
        for s in range(0, n, chunk):
            out[s:s + chunk] = np.argmax(self.logits(X[s:s + chunk]), axis=1)
        return out                      # argmax 并列时取编号小者（文档 §6.6 风险条）

    # ---------------------------------------------------------------- 损失 / 次梯度
    def _margin_mask(self, Z, yb, delta, loss_form):
        """返回 (M, mask)：M = hinge 违约矩阵（含对角置零），mask = 次梯度系数。"""
        n = len(yb)
        ar = np.arange(n)
        corr = Z[ar, yb][:, None]
        if loss_form == "cs":
            Zc = Z.copy()
            Zc[ar, yb] = -np.inf
            jstar = np.argmax(Zc, axis=1)
            viol = np.maximum(0.0, Z[ar, jstar] - corr[:, 0] + delta)
            M = np.zeros_like(Z)
            M[ar, jstar] = viol
        else:                            # 'ww'（默认）
            M = np.maximum(0.0, Z - corr + delta)
            M[ar, yb] = 0.0
        mask = (M > 0).astype(Z.dtype)
        mask[ar, yb] = -mask.sum(axis=1)
        return M, mask

    def loss_and_grad(self, Xb, yb, delta=1.0, loss_form="ww"):
        """返回 (loss, dW, db)。dtype 跟随输入（float32 训练 / float64 梯度检查）。"""
        n = len(yb)
        Z = Xb @ self.W + self.b                                   # (n, K)
        M, mask = self._margin_mask(Z, yb, delta, loss_form)
        loss = M.sum() / n + 0.5 * self.lam * np.sum(self.W * self.W)
        dW = Xb.T @ (mask / n) + self.lam * self.W
        db = mask.sum(axis=0) / n
        return loss, dW, db

    def loss_only(self, X, y, chunk=20000, delta=1.0, loss_form="ww"):
        """整集损失（含 L2），用于 val_loss 曲线。"""
        tot = 0.0
        n = X.shape[0]
        for s in range(0, n, chunk):
            Xb, yb = X[s:s + chunk], y[s:s + chunk]
            nb = len(yb)
            Z = Xb @ self.W + self.b
            M, _ = self._margin_mask(Z, yb, delta, loss_form)
            tot += M.sum()
        return tot / n + 0.5 * self.lam * np.sum(self.W * self.W)

    # ---------------------------------------------------------------- 更新
    def sgd_step(self, dW, db, lr):
        """朴素次梯度 SGD：θ ← θ − η∇J（§6.5 默认行 lr=1e-3）。"""
        self.t += 1
        self.W = self.W - lr * dW
        self.b = self.b - lr * db

    def pegasos_step(self, dW, db):
        """Pegasos 梯度步：η_t = 1/(λ t)（§6.2(d) 步骤 2）。"""
        self.t += 1
        eta = 1.0 / (self.lam * self.t)
        self.W = self.W - eta * dW
        self.b = self.b - eta * db

    def ball_project(self, mode="fro"):
        """球投影闭式（§6.2(d) 步骤 3）：保证 ‖·‖ ≤ 1/√λ。

        mode='fro'：按整个 W 的 Frobenius 范数投影（与 J 的 (λ/2)‖W‖_F² 正则一致）；
        mode='col'：按每一类列向量 w_c 的 2-范数投影（文档 §6.3 代码段的写法，对应 OvR）。
        """
        if mode == "off":
            return 0.0
        r = 1.0 / np.sqrt(self.lam)
        if mode == "fro":
            nrm = float(np.sqrt(np.sum(self.W * self.W)))
            if nrm > r:
                self.W = (self.W * (r / nrm)).astype(np.float32)
                self.n_proj_active += 1
                return r / nrm
            return 1.0
        if mode == "col":
            nrm = np.sqrt((self.W * self.W).sum(axis=0))
            scale = np.minimum(1.0, r / np.maximum(nrm, 1e-12))
            if np.any(scale < 1.0):
                self.n_proj_active += 1
            self.W = (self.W * scale).astype(np.float32)
            return float(scale.min())
        raise ValueError(mode)

    # ---------------------------------------------------------------- 训练
    def fit(self, Xtr_u8, ytr, prep, Xva, yva,
            lr=1e-3, epochs=60, batch_size=256, patience=5,
            update="sgd", proj="fro", loss_form="ww", delta=1.0,
            seed=20241005, log=print):
        """Xtr_u8: (n,784) uint8（增强后，含原图）；prep: Preprocessor（按 batch 标准化）。

        每个 epoch 末在 VAL 上算 hinge loss / acc；监视 val_acc 做早停（patience），
        并保存**最佳** W,b（早停后回滚到最佳）。返回 history 字典。
        """
        n = Xtr_u8.shape[0]
        rng = np.random.default_rng(seed)
        hist = dict(epoch=[], train_loss=[], val_loss=[], train_acc=[], val_acc=[],
                    epoch_sec=[], w_norm=[])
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
                loss, dW, db = self.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)
                if update == "sgd":
                    self.sgd_step(dW, db, lr)
                elif update == "pegasos":
                    self.pegasos_step(dW, db)
                else:
                    raise ValueError(update)
                if proj != "off":
                    self.ball_project(proj)
                run_loss += float(loss) * len(idx)
            ep_sec = time.perf_counter() - t0

            val_loss = float(self.loss_only(Xva, yva, loss_form=loss_form))
            val_acc = float(np.mean(self.predict(Xva) == yva))
            hist["epoch"].append(ep)
            hist["train_loss"].append(run_loss / n)
            hist["val_loss"].append(val_loss)
            hist["train_acc"].append(run_correct / n)
            hist["val_acc"].append(val_acc)
            hist["epoch_sec"].append(ep_sec)
            hist["w_norm"].append(float(np.sqrt(np.sum(self.W * self.W))))
            log(f"epoch {ep:3d}/{epochs}  train_loss={run_loss / n:.4f} "
                f"train_acc={run_correct / n:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f}  ‖W‖={hist['w_norm'][-1]:.2f} ({ep_sec:.1f}s)")

            if val_acc > best["acc"] + 1e-12:
                best = dict(acc=val_acc, epoch=ep, W=self.W.copy(), b=self.b.copy())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    log(f"早停触发：连续 {patience} 个 epoch 未刷新 val_acc"
                        f"（最佳 epoch={best['epoch']}）")
                    break

        self.W, self.b = best["W"], best["b"]
        hist["best_epoch"] = best["epoch"]
        hist["n_proj_active"] = self.n_proj_active
        return hist

    # ---------------------------------------------------------------- 持久化
    def save(self, path):
        np.savez(path, W=self.W, b=self.b, lam=np.float64(self.lam))

    @staticmethod
    def load(path):
        z = np.load(path)
        m = LinearSVM(n_features=z["W"].shape[0], n_classes=z["W"].shape[1],
                      lam=float(z["lam"]))
        m.W = z["W"]
        m.b = z["b"]
        return m


# --------------------------------------------------------------------------
# 梯度数值检查（文档 §6.3：hinge 在边界不可微 ⇒ 检查点须选在远离边界的样本上）
# --------------------------------------------------------------------------
def grad_check(model, X, y, seed=0, n_sample=20, n_probe=20, eps=1e-5, tol=1e-6,
               loss_form="ww", delta=1.0, safe=0.05):
    """中心差分 vs 解析次梯度。有限差分只用于**正确性断言**，不是自动微分（合规）。

    safe：只保留 |z_j − z_y + Δ| > safe 的样本（远离 hinge 折点），
    否则中心差分会跨过不可微点、与次梯度对不上（文档 §6.3 的提示）。
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(n_sample * 4, X.shape[0]), replace=False)
    Xb_all = X[idx].astype(np.float64)
    yb_all = np.asarray(y)[idx].astype(np.int64)

    m64 = LinearSVM(model.n_features, model.n_classes, lam=model.lam, seed=seed)
    m64.W = model.W.astype(np.float64)
    m64.b = model.b.astype(np.float64)

    # 远离边界筛选
    Z = Xb_all @ m64.W + m64.b
    corr = Z[np.arange(len(yb_all)), yb_all][:, None]
    gap = np.abs(Z - corr + delta)
    gap[np.arange(len(yb_all)), yb_all] = np.inf
    ok = gap.min(axis=1) > safe
    Xb, yb = Xb_all[ok][:n_sample], yb_all[ok][:n_sample]
    if len(yb) < 5:                      # 极端情况下放宽
        Xb, yb = Xb_all[:n_sample], yb_all[:n_sample]

    _, dW, db = m64.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)

    def rel(g_num, g_ana):
        return abs(g_num - g_ana) / max(1.0, abs(g_num) + abs(g_ana))

    rows_W, rows_b = [], []
    flat_n = model.n_features * model.n_classes
    probes = rng.choice(flat_n, size=min(n_probe, flat_n), replace=False)
    for p in probes:
        i, j = divmod(int(p), model.n_classes)
        w0 = m64.W[i, j]
        m64.W[i, j] = w0 + eps
        lp = m64.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)[0]
        m64.W[i, j] = w0 - eps
        lm = m64.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)[0]
        m64.W[i, j] = w0
        g_num = float((lp - lm) / (2 * eps))
        rows_W.append((i, j, g_num, float(dW[i, j]), rel(g_num, float(dW[i, j]))))

    for j in rng.choice(model.n_classes, size=min(5, model.n_classes), replace=False):
        j = int(j)
        b0 = m64.b[j]
        m64.b[j] = b0 + eps
        lp = m64.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)[0]
        m64.b[j] = b0 - eps
        lm = m64.loss_and_grad(Xb, yb, delta=delta, loss_form=loss_form)[0]
        m64.b[j] = b0
        g_num = float((lp - lm) / (2 * eps))
        rows_b.append((j, g_num, float(db[j]), rel(g_num, float(db[j]))))

    rel_W = np.array([r[4] for r in rows_W])
    rel_b = np.array([r[3] for r in rows_b])
    return dict(
        n_sample=len(yb), n_probe_W=len(rows_W), n_probe_b=len(rows_b), eps=eps, tol=tol,
        safe=safe, loss_form=loss_form,
        max_rel_W=float(rel_W.max()), mean_rel_W=float(rel_W.mean()),
        max_rel_b=float(rel_b.max()), mean_rel_b=float(rel_b.mean()),
        passed=bool(rel_W.max() < tol and rel_b.max() < tol),
        rows_W=rows_W, rows_b=rows_b,
    )
