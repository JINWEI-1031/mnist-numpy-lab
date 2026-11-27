"""路线 02 / 方案 A 梯度数值校验 + 三个 sanity check —— 02 文档 §2.9 协议 / §3.9 本方案要点。

运行：python gradcheck.py

校验协议（§2.9）：
  - 中心差分 g = (L(θ+h) - L(θ-h)) / (2h)，h=1e-5，**float64**
  - 被检网络缩小为 [4,5,6,3,2]（与产品的 W1..W4 + 3 个 BN 块结构一致），N=4
  - 每个独立张量至少抽 20 坐标（张量更小时全查）
  - 随机性：Dropout 先关闭（keep_p=1.0），再**固定 mask** 校验 /p 缩放；差分两侧走同一 mask
  - **BN（§3.9 第 1 条）**：必须在 training=True（用 batch 统计）下校验，且**暂停 running EMA**
    （update_running=False），否则 L(θ+h)/L(θ-h) 两次前向会改写模型状态
  - 相对误差：逐坐标 e_j = |ana-num| / max(|ana|,|num|,1e-12)；张量整体用 2-范数比

分层顺序（§3.9 第 3 条映射到本实现，从后往前隔离 bug）：
  Step1 dlogits → Step2 Affine4 → Step3 BN3(γ3/β3) → Step4 Affine3
  → Step5 固定 mask 开 Dropout → Step6 块2 → Step7 块1 → Step8 开 L2 → 三个 sanity
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from mlp import (backward, forward, init_opt_state, init_params,  # noqa: E402
                  learnable_keys, optimizer_step, softmax_cross_entropy)

H = 1e-5
DTYPE = np.float64
ZERO_TOL = 1e-9      # 「共同为零」判据（§2.9 末条）：解析与数值同时落在此带内不计为误差


# --------------------------------------------------------------------------
# 相对误差（§2.9）
# --------------------------------------------------------------------------
def rel_err(ana, num):
    denom = np.maximum(np.maximum(np.abs(ana), np.abs(num)), 1e-12)
    return np.abs(ana - num) / denom


def joint_zero(ana, num, tol=ZERO_TOL):
    """解析与数值**同时接近零**的坐标（§2.9：单独标记，不要制造除零误报）。

    本方案的典型来源：BN 对输入平移不变 ⇒ ∂L/∂b_l = Σ_i G_U_l,i ≡ 0（见 check_bias_redundancy），
    数值差分只剩 ~1e-13 的浮点噪声，若不做此标记会虚报 rel=1.0 的假失败。
    """
    return np.maximum(np.abs(ana), np.abs(num)) < tol


def tensor_rel(ana, num):
    return (np.linalg.norm(ana - num)
            / (np.linalg.norm(ana) + np.linalg.norm(num) + 1e-12))


def sample_coords(shape, n_min=20, rng=None):
    """每个张量至少抽 n_min 个坐标（§2.9：不要拼接后纯随机，否则小偏置张量永远查不到）。"""
    size = int(np.prod(shape))
    if size <= n_min:
        return np.arange(size)
    return rng.choice(size, size=n_min, replace=False)


def verdict(e):
    if e < 1e-7:
        return "优秀"
    if e < 1e-6:
        return "可接受"
    if e < 1e-4:
        return "kink可接受"
    if e < 1e-2:
        return "需调查"
    return "失败"


# --------------------------------------------------------------------------
# 一次完整校验：解析梯度 vs 中心差分
# --------------------------------------------------------------------------
def check_tensors(params, X, y, l2, keep_p, masks, keys=None, n_min=20, tag="", rng=None):
    """返回 (ok, rows)。masks=(M,)；keep_p=1.0 时表示关闭 Dropout。

    差分两侧与解析梯度必须走**同一随机路径**（§2.9），且 BN 的 running 统计必须暂停更新（§3.9）。
    """
    rng = rng or np.random.default_rng(0)

    def f(p):
        lg, _ = forward(X, p, training=True, keep_p=keep_p, masks=masks,
                        update_running=False)
        loss, _ = softmax_cross_entropy(lg, y, l2, p)
        return loss

    logits, cache = forward(X, params, training=True, keep_p=keep_p, masks=masks,
                            update_running=False)
    _, dlogits = softmax_cross_entropy(logits, y, l2, params)
    grads = backward(dlogits, cache, params, l2)

    keys = keys or learnable_keys(params)
    rows, ok = [], True
    for k in keys:
        flat_n = int(np.prod(params[k].shape))
        coords = sample_coords(params[k].shape, n_min, rng)
        ana = grads[k].reshape(-1)[coords]
        num = np.empty(len(coords), dtype=DTYPE)
        flat = params[k].reshape(-1)
        old = flat.copy()
        for i, c in enumerate(coords):
            flat[c] = old[c] + H
            fp = f(params)
            flat[c] = old[c] - H
            fm = f(params)
            flat[c] = old[c]
            num[i] = (fp - fm) / (2.0 * H)
        z = joint_zero(ana, num)
        nz = int(z.sum())
        keep = ~z
        if keep.any():
            per = rel_err(ana[keep], num[keep])
            worst = float(per.max())
            mean = float(per.mean())
            overall = tensor_rel(ana[keep], num[keep])
        else:
            worst = mean = overall = 0.0
        v = verdict(worst) if not z.all() else "共同为零"
        if worst >= 1e-4:
            ok = False
        rows.append((f"{tag}{k}" + (f"(零{nz})" if nz else ""), flat_n,
                     len(coords) - nz, mean, worst, overall, v))
    return ok, rows


def check_bias_redundancy(params, X, y, l2=0.0, keep_p=0.9, masks=None):
    """【本方案特有】BN 位于 Affine 之后 ⇒ 网络对 U_l 的平移不变 ⇒ ∂L/∂b_l ≡ 0（l=1..3）。

    推导：Σ_i Û_i = 0（每列已中心化），代入 §2.4(e) 紧凑式得
        Σ_i G_U_i = (inv/N)·[N·ΣQ − N·ΣQ − (Σ_i Û_i)⊙(Σ_i Q_i⊙Û_i)] = 0
    即 db_1 = db_2 = db_3 **解析恒等于 0**，b_4（输出层，不经 BN）不受此约束。
    这里显式断言"解析与数值同时为零"，把它从"假失败"变成"可验证的数学性质"。
    """
    logits, cache = forward(X, params, training=True, keep_p=keep_p, masks=masks,
                            update_running=False)
    _, dlogits = softmax_cross_entropy(logits, y, l2, params)
    grads = backward(dlogits, cache, params, l2)
    rows, ok = [], True
    for l in (1, 2, 3, 4):
        a = float(np.abs(grads[f"b{l}"]).max())
        if l <= 3:
            good = a < 1e-10
            note = "BN 平移不变 ⇒ 恒 0（预期）"
        else:
            good = a > 1e-12
            note = "输出层，不经 BN ⇒ 应非零"
        ok &= good
        rows.append((f"db{l}", a, note, "PASS" if good else "FAIL"))
    print(f"    {'张量':<10}{'max|解析|':>14}  说明")
    for name, a, note, verdict_ in rows:
        print(f"    {name:<10}{a:>14.2e}  {note}  {verdict_}")
    return ok


def check_logits(params, X, y, keep_p=1.0, masks=None, n_min=20,
                 rng=np.random.default_rng(0)):
    """Step1：单独校验 Δ4=(P-Y)/N（对 logits 做中心差分）。"""
    logits, _ = forward(X, params, training=True, keep_p=keep_p, masks=masks,
                        update_running=False)
    _, dlogits = softmax_cross_entropy(logits, y, 0.0, params)
    rng2 = np.random.default_rng(1)
    coords = sample_coords(logits.shape, n_min, rng2)
    flat = logits.reshape(-1)
    ana = dlogits.reshape(-1)[coords]
    num = np.empty(len(coords), dtype=DTYPE)
    old = flat.copy()

    def f(lg):
        return softmax_cross_entropy(lg.reshape(logits.shape), y, 0.0, params)[0]

    for i, c in enumerate(coords):
        flat[c] = old[c] + H
        fp = f(flat)
        flat[c] = old[c] - H
        fm = f(flat)
        flat[c] = old[c]
        num[i] = (fp - fm) / (2.0 * H)
    e = rel_err(ana, num)
    worst = float(e.max())
    return worst < 1e-4, [("dlogits(Δ4)", int(logits.size), len(coords),
                           float(e.mean()), worst, tensor_rel(ana, num), verdict(worst))]


def make_case(seed=7, dims=(4, 5, 6, 3, 2), n=4):
    rng = np.random.default_rng(seed)
    params = init_params(list(dims), rng, dtype=DTYPE)
    X = rng.standard_normal((n, dims[0])) * 0.5
    y = rng.integers(0, dims[-1], size=n)
    return params, X, y


def print_rows(rows):
    print(f"    {'张量':<16}{'参数数':>8}{'抽查':>6}{'平均rel':>12}{'最差rel':>12}{'整体rel':>12}  判定")
    for name, size, nchk, mean, worst, overall, v in rows:
        print(f"    {name:<16}{size:>8}{nchk:>6}{mean:>12.2e}{worst:>12.2e}{overall:>12.2e}  {v}")


# --------------------------------------------------------------------------
# 三个 sanity check（§2.9 末尾；第 2 条针对 BN 改写）
# --------------------------------------------------------------------------
def sanity_overfit():
    """① 小数据过拟合：64 张训练图，关正则（keep_p=1.0, λ=0），Adam 训 300 step → acc 必须 100%。

    步长取 1e-2 而非方案 B 的 1e-3：探针 `tmp/_a_overfit_probe.py` 实测，加 BN 后
    CE 下降变慢（lr=1e-3/300 step 只到 5.16e-02，lr=1e-2/300 step 到 7.10e-04），
    300 step 内 acc 三档都已是 1.0000。这是**校验脚本的判别参数**，不是模型超参。
    """
    tr_x, tr_y, _, _ = common.load_mnist()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tr_x), 64, replace=False)
    X = tr_x[idx].astype(np.float64).reshape(64, 784) / 255.0
    yv = tr_y[idx]
    params = init_params([784, 64, 32, 16, 10], np.random.default_rng(1), dtype=np.float64)
    state = init_opt_state(params)
    loss = np.nan
    for _ in range(300):
        logits, cache = forward(X, params, training=True, keep_p=1.0,
                                rng=np.random.default_rng(2))
        loss, dlogits = softmax_cross_entropy(logits, yv, 0.0, params)
        grads = backward(dlogits, cache, params, 0.0)
        optimizer_step(params, grads, state, 1e-2, kind="adam")
    acc = float(np.mean(forward(X, params, training=False)[0].argmax(axis=1) == yv))
    ok = acc >= 0.999 and np.isfinite(loss) and loss < 1e-2
    print(f"    64 张 / 300 step / lr=1e-2 → train_acc={acc:.4f}, final_loss={loss:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def sanity_bn_batch_consistency():
    """② BN 训练/推理一致性（§2.9 sanity 2）：先跑若干 step 让 running 统计被 EMA 填充，
    再对同一批图分别用 batch=1 与 batch=64 做 training=False forward，logits 最大差应 < 1e-5。
    差很多 = 推理期没用 running 统计。"""
    params, X_big, y_big = make_case(seed=11, dims=(8, 6, 5, 4, 3), n=6)
    state = init_opt_state(params)
    rng = np.random.default_rng(3)
    for _ in range(30):                       # 让 running_mean/var 被 EMA 更新
        logits, cache = forward(X_big, params, training=True, keep_p=1.0, rng=rng)
        _, dlogits = softmax_cross_entropy(logits, y_big, 0.0, params)
        grads = backward(dlogits, cache, params, 0.0)
        optimizer_step(params, grads, state, 1e-3, kind="adam")

    X = X_big[:4]
    l64, _ = forward(X, params, training=False)
    l1 = np.vstack([forward(X[i:i + 1], params, training=False)[0] for i in range(len(X))])
    d = float(np.abs(l64 - l1).max())
    ok = d < 1e-5
    print(f"    |logits(batch=64,infer) - logits(batch=1,infer)| 最大差={d:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def sanity_save_load():
    """③ 保存—加载一致性：np.savez_compressed 往返后同一批图的 logits 逐位一致。
    方案 A 必须把 running_mean/running_var 一起存（§2.11 第 3 条：最常被忘）。"""
    params, X, _ = make_case(seed=13, dims=(8, 6, 5, 4, 3), n=5)
    before = forward(X, params, training=False)[0]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp_gradcheck_roundtrip.npz")
    np.savez_compressed(p, **params)
    loaded = {k: v.astype(np.float64) for k, v in np.load(p, allow_pickle=False).items()}
    after = forward(X, loaded, training=False)[0]
    d = float(np.abs(before - after).max())
    os.remove(p)
    missing = [k for k in params if k not in loaded]
    ok = (d == 0.0) and not missing
    print(f"    savez 往返后 logits 最大差={d:.2e}，缺失键={missing or '无'}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("路线 02 / 方案 A 梯度数值校验（float64, h=1e-5, 小网络 [4,5,6,3,2], N=4）")
    print("BN：training=True（batch 统计）+ update_running=False（暂停 EMA）")
    print("=" * 78)
    all_ok = True
    params, X, y = make_case()

    print("\n[Step 1] Softmax+CE 的 Δ4=(P-Y)/N")
    ok, rows = check_logits(params, X, y)
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 2] 输出层 Affine4（关 Dropout keep_p=1.0、L2=0）")
    ok, rows = check_tensors(params, X, y, 0.0, 1.0, None, keys=["W4", "b4"])
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 3] 块3 的 BN3 反向六条公式（dγ3/dβ3）—— 最易错，单独测")
    ok, rows = check_tensors(params, X, y, 0.0, 1.0, None, keys=["gamma3", "beta3"])
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 4] 块3 的 Affine3（dW3/db3，验证 G_U3 已正确穿过 BN3）+ ReLU3")
    ok, rows = check_tensors(params, X, y, 0.0, 1.0, None, keys=["W3", "b3"])
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 5] 固定 mask 开 Dropout(keep_p=0.90)，验证 /p 缩放与反向复用同一 mask")
    _, c0 = forward(X, params, training=True, keep_p=0.9, rng=np.random.default_rng(5),
                    update_running=False)
    masks = (c0["M"],)
    ok, rows = check_tensors(params, X, y, 0.0, 0.9, masks)
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 6] 块2（BN2 → Affine2）")
    ok, rows = check_tensors(params, X, y, 0.0, 0.9, masks, keys=["gamma2", "beta2"])
    print_rows(rows)
    all_ok &= ok
    ok, rows = check_tensors(params, X, y, 0.0, 0.9, masks, keys=["W2", "b2"])
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 7] 块1（BN1 → Affine1，最深，梯度最小）")
    ok, rows = check_tensors(params, X, y, 0.0, 0.9, masks, keys=["gamma1", "beta1"])
    print_rows(rows)
    all_ok &= ok
    ok, rows = check_tensors(params, X, y, 0.0, 0.9, masks, keys=["W1", "b1"])
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 8] 再开 L2(λ=5e-5)，确认 dW 里的 +λW 项且 L2 未误加到 γ/β/b")
    ok, rows = check_tensors(params, X, y, 5e-5, 0.9, masks)
    print_rows(rows)
    all_ok &= ok

    print("\n[附注] BN 的偏置冗余性：db1/db2/db3 应解析恒等于 0，db4 应非零")
    all_ok &= check_bias_redundancy(params, X, y, 5e-5, 0.9, masks)

    print("\n[Sanity 1] 小数据过拟合（64 张真实图 / 300 step / 关正则）")
    all_ok &= sanity_overfit()
    print("[Sanity 2] BN 训练/推理一致性（batch=1 vs batch=64，均 training=False）")
    all_ok &= sanity_bn_batch_consistency()
    print("[Sanity 3] 保存—加载一致性（含 running_mean/running_var）")
    all_ok &= sanity_save_load()

    print("\n" + "=" * 78)
    print("总判定：" + ("全部通过 ✅ 可进入冒烟测试与全量训练" if all_ok else "存在未通过项 ❌ 禁止开跑"))
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
