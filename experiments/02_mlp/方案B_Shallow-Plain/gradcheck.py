"""路线 02 / 方案 B 梯度数值校验 + 三个 sanity check —— 02 文档 §2.9 协议 / §4.8 本方案要点。

运行：python gradcheck.py

校验协议（§2.9）：
  - 中心差分 g = (L(θ+h) - L(θ-h)) / (2h)，h=1e-5，**float64**
  - 被检网络缩小为 [4,5,3,2]（三层，与产品的 W1/W2/W3 结构一致），N=4
  - 每个独立张量至少抽 20 坐标（张量更小时全查）
  - 随机性：Dropout 先关闭（keep_p=1.0），再**固定 mask** 校验 /p 缩放；差分两侧走同一 mask
  - 相对误差：逐坐标 e_j = |ana-num| / max(|ana|,|num|,1e-12)；张量整体用 2-范数比

分层顺序（§4.8 第 3 条，从后往前隔离 bug）：
  Step1 dlogits → Step2 W3/b3 → Step3 W2/b2 → Step4 W1/b1
  → Step5 固定 mask 开 Dropout → Step6 开 L2 → Step7~9 三个 sanity
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from mlp import (backward, forward, init_opt_state, init_params,  # noqa: E402
                  optimizer_step, softmax_cross_entropy)

H = 1e-5
DTYPE = np.float64


# --------------------------------------------------------------------------
# 相对误差（§2.9）
# --------------------------------------------------------------------------
def rel_err(ana, num):
    denom = np.maximum(np.maximum(np.abs(ana), np.abs(num)), 1e-12)
    return np.abs(ana - num) / denom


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
    """返回 (ok, rows)。masks=None 表示本次关闭 Dropout（keep_p 应为 (1.0,1.0)）。"""
    # 先确定 mask：未提供时先采样一次并固定下来。差分两侧与解析梯度必须走同一随机路径（§2.9）。
    rng = rng or np.random.default_rng(0)
    if masks is None:
        _, c0 = forward(X, params, training=True, keep_p=keep_p, rng=rng)
        masks = (c0["M1"], c0["M2"])

    logits, cache = forward(X, params, training=True, keep_p=keep_p, masks=masks)
    _, dlogits = softmax_cross_entropy(logits, y, l2, params)
    grads = backward(dlogits, cache, params, l2)

    def f(p):
        lg, _ = forward(X, p, training=True, keep_p=keep_p, masks=masks)
        loss, _ = softmax_cross_entropy(lg, y, l2, p)
        return loss

    keys = keys or [k for k in params if k.startswith(("W", "b"))]
    rows, ok = [], True
    for k in keys:
        flat_n = int(np.prod(params[k].shape))
        coords = sample_coords(params[k].shape, n_min, rng)
        ana = grads[k].reshape(-1)[coords]
        num = np.empty(len(coords), dtype=DTYPE)
        old = params[k].reshape(-1).copy()
        flat = params[k].reshape(-1)
        for i, c in enumerate(coords):
            flat[c] = old[c] + H
            fp = f(params)
            flat[c] = old[c] - H
            fm = f(params)
            flat[c] = old[c]
            num[i] = (fp - fm) / (2.0 * H)
        per = rel_err(ana, num)
        worst = float(per.max())
        mean = float(per.mean())
        overall = tensor_rel(ana, num)          # §2.9 张量整体式（在抽查坐标子集上）
        v = verdict(worst)
        if worst >= 1e-4:
            ok = False
        rows.append((f"{tag}{k}", flat_n, len(coords), mean, worst, overall, v))
    return ok, rows


def check_logits(params, X, y, keep_p=(1.0, 1.0), masks=None, n_min=20,
                 rng=np.random.default_rng(0)):
    """Step1：单独校验 Δ3=(P-Y)/N（对 logits 做中心差分）。"""
    if masks is None:
        _, c0 = forward(X, params, training=True, keep_p=keep_p, rng=rng)
        masks = (c0["M1"], c0["M2"])
    logits, _ = forward(X, params, training=True, keep_p=keep_p, masks=masks)
    _, dlogits = softmax_cross_entropy(logits, y, 0.0, params)
    rng = np.random.default_rng(1)
    coords = sample_coords(logits.shape, n_min, rng)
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
    return worst < 1e-4, [("dlogits(Δ3)", int(logits.size), len(coords),
                           float(e.mean()), worst, tensor_rel(ana, num), verdict(worst))]


def make_case(seed=7, dims=(4, 5, 3, 2), n=4):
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
# 三个 sanity check（§2.9 末尾）
# --------------------------------------------------------------------------
def sanity_overfit():
    """① 小数据过拟合：64 张训练图，关正则（keep_p=1.0, λ=0），Adam 训 300 step → acc 必须 100%。"""
    tr_x, tr_y, _, _ = common.load_mnist()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tr_x), 64, replace=False)
    X = tr_x[idx].astype(np.float64).reshape(64, 784) / 255.0
    yv = tr_y[idx]
    params = init_params([784, 64, 32, 10], np.random.default_rng(1), dtype=np.float64)
    state = init_opt_state(params)
    for _ in range(300):
        logits, cache = forward(X, params, training=True, keep_p=(1.0, 1.0),
                                rng=np.random.default_rng(2))
        loss, dlogits = softmax_cross_entropy(logits, yv, 0.0, params)
        grads = backward(dlogits, cache, params, 0.0)
        optimizer_step(params, grads, state, 1e-3, kind="adam")
    acc = float(np.mean(forward(X, params, training=False)[0].argmax(axis=1) == yv))
    ok = acc >= 0.999 and np.isfinite(loss) and loss < 1e-2
    print(f"    64 张 / 300 step → train_acc={acc:.4f}, final_loss={loss:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def sanity_train_infer():
    """② 训练/推理一致性：keep_p=1.0 的 training=True 与 training=False 的 logits 必须逐位一致。"""
    params, X, _ = make_case(seed=11, dims=(8, 6, 5, 3), n=6)
    l_tr, _ = forward(X, params, training=True, keep_p=(1.0, 1.0), rng=np.random.default_rng(3))
    l_inf1, _ = forward(X, params, training=False)
    l_inf2, _ = forward(X, params, training=False)
    d = max(float(np.abs(l_tr - l_inf1).max()), float(np.abs(l_inf1 - l_inf2).max()))
    ok = d < 1e-12
    print(f"    |logits(train,keep=1.0) - logits(infer)| 最大差={d:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def sanity_save_load():
    """③ 保存—加载一致性：np.savez_compressed 往返后同一批图的 logits 逐位一致。"""
    params, X, _ = make_case(seed=13, dims=(8, 6, 5, 3), n=5)
    before = forward(X, params, training=False)[0]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp_gradcheck_roundtrip.npz")
    np.savez_compressed(p, **params)
    loaded = {k: v.astype(np.float64) for k, v in np.load(p, allow_pickle=False).items()}
    after = forward(X, loaded, training=False)[0]
    d = float(np.abs(before - after).max())
    os.remove(p)
    ok = d == 0.0
    print(f"    savez 往返后 logits 最大差={d:.2e}  {'PASS' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
def main():
    print("=" * 74)
    print("路线 02 / 方案 B 梯度数值校验（float64, h=1e-5, 小网络 [4,5,3,2], N=4）")
    print("=" * 74)
    all_ok = True
    params, X, y = make_case()

    print("\n[Step 1] Softmax+CE 的 Δ3=(P-Y)/N")
    ok, rows = check_logits(params, X, y)
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 2-4] 关 Dropout(keep_p=1.0)、L2=0，逐层从后往前")
    for keys, label in [(["W3", "b3"], "输出层 Affine3"),
                        (["W2", "b2"], "+ReLU2/Affine2"),
                        (["W1", "b1"], "+ReLU1/Affine1(最深)")]:
        ok, rows = check_tensors(params, X, y, 0.0, (1.0, 1.0), None, keys=keys)
        print(f"    -- {label}")
        print_rows(rows)
        all_ok &= ok

    print("\n[Step 5] 固定 mask 开 Dropout(keep_p=0.90)，验证 /p 缩放与反向复用同一 mask")
    _, cache0 = forward(X, params, training=True, keep_p=(0.9, 0.9), rng=np.random.default_rng(5))
    masks = (cache0["M1"], cache0["M2"])
    ok, rows = check_tensors(params, X, y, 0.0, (0.9, 0.9), masks)
    print_rows(rows)
    all_ok &= ok

    print("\n[Step 6] 再开 L2(λ=1e-4)，确认 dW 里的 +λW 项正确")
    ok, rows = check_tensors(params, X, y, 1e-4, (0.9, 0.9), masks)
    print_rows(rows)
    all_ok &= ok

    print("\n[Sanity 1] 小数据过拟合（64 张真实图 / 300 step / 关正则）")
    all_ok &= sanity_overfit()
    print("[Sanity 2] 训练/推理一致性")
    all_ok &= sanity_train_infer()
    print("[Sanity 3] 保存—加载一致性")
    all_ok &= sanity_save_load()

    print("\n" + "=" * 74)
    print("总判定：" + ("全部通过 ✅ 可进入冒烟测试与全量训练" if all_ok else "存在未通过项 ❌ 禁止开跑"))
    print("=" * 74)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
