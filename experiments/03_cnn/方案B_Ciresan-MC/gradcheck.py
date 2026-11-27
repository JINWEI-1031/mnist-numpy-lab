"""路线 03 / **方案 B「Ciresan-MC」** 梯度数值校验 —— 文档 §7（方法 / 判据 / 三个坑）。

以方案 A 的同名脚本为底本改造，差异只有四处：
  1. 卷积用例新增 **5×5**（k5 s1 p0 = conv1 的实配；k5 s1 p2 = conv2 的实配）；
  2. Step 9 整网输入改为 **(N,1,32,32)**（pad 2 后的尺寸），variant = B / Bs；
  3. 三个 sanity 的输入同步 pad 到 32×32；
  4. 参数量核对改为文档 §4.1 逐层表之和 **316,340**。

运行：python gradcheck.py

协议（§7.1）：中心差分 g = (L(θ+h) − L(θ−h)) / (2h)，**h=1e-5、float64**。
判据（§7.2）：rel = |num−ana| / max(1, |num|+|ana|)；<1e-7 优秀，<1e-5 可接受，
            1e-5~1e-4 警惕（先看是否落在 ReLU/Max 的 kink 上），>=1e-4 视为失败。

§7.2 的分母含 max(1,·)，会把**小梯度上的相对误差压小**（可能放过真 bug）。
本脚本同时给出"按自身量级"的严格相对误差 `rel_strict`，两者任一 >=1e-4 即判失败。

随机性关闭（§7.3 坑 2）：
  - BN：training=True（用 batch 统计），但 **update_running=False**（暂停 EMA），
    否则 L(θ+h) 与 L(θ−h) 两次前向会改写同一个 running 统计，差分算的东西就不再是同一个函数。
  - Dropout：先 keep_p=1.0 全关，再**固定 mask** 校验 1/p 缩放（两侧走同一随机路径）。

分层顺序（§7.3 第 3 条，从后往前，一次只加一层，失败能立刻定位）：
  Step1 Softmax+CE → Step2 FC → Step3 Flatten → Step4 MaxPool argmax
  → Step5 ReLU/Dropout → Step6 BN2d 六条公式 → Step7 Conv dW(im2col)
  → Step8 Conv dX(col2im 累加) → Step9 整网 Modern-LeNet → 三个 sanity check
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import cnn  # noqa: E402
from layers import (bn2d_backward, bn2d_forward, conv_backward, conv_forward,  # noqa: E402
                    dropout_backward, dropout_forward, fc_backward, fc_forward,
                    im2col_indices, maxpool_backward, maxpool_forward, relu_backward)
from loss import softmax_cross_entropy  # noqa: E402
from optim import init_opt_state, learnable_keys, optimizer_step  # noqa: E402

H = 1e-5
DTYPE = np.float64
FAIL_REL = 1e-4          # §7.2：>=1e-4 视为失败


# --------------------------------------------------------------------------
# 通用差分工具
# --------------------------------------------------------------------------
def rel_doc(ana, num):
    """§7.2 判据（含 max(1,·)）。"""
    return np.abs(ana - num) / np.maximum(1.0, np.abs(ana) + np.abs(num))


def rel_strict(ana, num):
    """补充判据：按梯度自身量级归一，避免 max(1,·) 掩盖小梯度上的真实误差。"""
    scale = np.maximum(np.abs(ana), np.abs(num))
    return np.where(scale > 1e-6, np.abs(ana - num) / np.maximum(scale, 1e-12), 0.0)


def sample_coords(shape, n_min, rng):
    size = int(np.prod(shape))
    return np.arange(size) if size <= n_min else rng.choice(size, size=n_min, replace=False)


_ROWS = []


def _pair(fact, arr, c, old, h):
    """一次 +h / −h 的前向，返回 (中心差分值, 活动模式是否翻转)。"""
    flat = arr.reshape(-1)
    flat[c] = old + h
    lp, ap = fact()
    flat[c] = old - h
    lm, am = fact()
    flat[c] = old
    return (lp - lm) / (2.0 * h), (ap != am)


def report(tag, tensors, ana_map, f, n_min=20, rng=None, fact=None, h=H):
    """对每个张量抽 ≥n_min 个坐标做差分对比；返回是否全部通过。

    两种调用形式（避免同一侧前向跑两遍）：
      `f`     → 返回标量 loss（无 kink 检测）
      `fact`  → 返回 **(loss, 活动模式指纹)**；指纹 = ReLU 导通图 (V>0) + MaxPool argmax 路由。
    若某个坐标在 +h 与 −h 之间指纹变了，说明该处存在 ReLU/Max 的不可微点（§7.3 坑 1），
    中心差分跨过 kink 会得到错误梯度 —— 这是**测量失效**而非代码 bug。
    处理：把 h 缩到 h/8 重试。指纹一致且梯度对得上 ⇒ 记「kink 已排除」；
    仍不一致 ⇒ 记「疑点」并按失败论处，要求人工回查。
    """
    rng = rng or np.random.default_rng(0)
    if fact is None:
        def fact():                       # noqa: F811  统一接口：返回 (loss, 指纹)
            return f(), b""
    ok = True
    for name, arr in tensors.items():
        coords = sample_coords(arr.shape, n_min, rng)
        ana = ana_map[name].reshape(-1)[coords]
        flat_arr = arr.reshape(-1)
        old = flat_arr.copy()

        num = np.empty(len(coords), dtype=DTYPE)
        flip = np.zeros(len(coords), dtype=bool)
        for i, c in enumerate(coords):
            num[i], flip[i] = _pair(fact, arr, c, old[c], h)
        n_flip0 = int(flip.sum())

        # h/8 重试：kink 距离有限时，缩小差分步长可以把 kink 排除到区间之外
        resolved = 0
        for i in np.flatnonzero(flip):
            v2, f2 = _pair(fact, arr, coords[i], old[coords[i]], h / 8.0)
            if not f2:
                num[i] = v2
                flip[i] = False
                resolved += 1

        keep = ~flip
        rd, rs = rel_doc(ana, num), rel_strict(ana, num)
        worst_kept = max(float(rd[keep].max()), float(rs[keep].max())) if keep.any() else 0.0
        ok &= (not flip.any()) and worst_kept < FAIL_REL
        note = verdict(worst_kept)
        if n_flip0:
            note += f"（kink {n_flip0}，h/8 排除 {resolved}，残留 {int(flip.sum())}）"
        _ROWS.append((tag + name, int(arr.size), len(coords), float(rs[keep].mean())
                      if keep.any() else float("nan"), worst_kept,
                      float(np.abs(ana - num)[keep].max()) if keep.any() else float("nan"),
                      note))
    return ok


def abs_err(ana, num):
    return float(np.abs(ana - num).max())


def verdict(e):
    if e < 1e-7:
        return "优秀"
    if e < 1e-5:
        return "可接受"
    if e < FAIL_REL:
        return "警惕(kink?)"
    return "失败"


def print_rows(title):
    print(f"\n{title}")
    print(f"    {'张量':<24}{'元素数':>9}{'抽查':>6}{'严格平均':>12}{'最差rel':>12}{'最大绝对差':>13}  判定")
    for name, size, nchk, mean, worst, ae, v in _ROWS:
        print(f"    {name:<24}{size:>9}{nchk:>6}{mean:>12.2e}{worst:>12.2e}{ae:>13.2e}  {v}")
    _ROWS.clear()


# --------------------------------------------------------------------------
# Step 1：Softmax + CE 联合梯度 ∂L/∂z = (p − onehot)/m
# --------------------------------------------------------------------------
def step1(rng):
    n, k = 6, 10
    logits = (rng.standard_normal((n, k)) * 1.5).astype(DTYPE)
    y = rng.integers(0, k, size=n)
    _, dlogits = softmax_cross_entropy(logits, y)
    ok = report("ce.", {"logits": logits}, {"logits": dlogits},
                lambda: softmax_cross_entropy(logits, y)[0], rng=rng)
    print_rows("[Step 1] Softmax + Cross-Entropy 的 dz = (P − Y)/m（§3.2(a)）")
    return ok


# --------------------------------------------------------------------------
# Step 2：全连接层 dW / db / dX（§3.2 b）
# --------------------------------------------------------------------------
def step2(rng):
    X = rng.standard_normal((5, 7)).astype(DTYPE)
    W = rng.standard_normal((7, 4)).astype(DTYPE)
    b = rng.standard_normal(4).astype(DTYPE)
    T = rng.standard_normal((5, 4)).astype(DTYPE)
    Y, cache = fc_forward(X, W, b)
    dX, dW, db = fc_backward(T.copy(), cache)
    ok = report("fc.", {"X": X, "W": W, "b": b}, {"X": dX, "W": dW, "b": db},
                lambda: float(np.sum(fc_forward(X, W, b)[0] * T)), rng=rng)
    print_rows("[Step 2] 全连接层 dX / dW / db（§3.2(b)）")
    return ok


# --------------------------------------------------------------------------
# Step 3：Flatten 的伴随 = 按 C-order reshape 回去（§1.2）
# --------------------------------------------------------------------------
def step3(rng):
    X = rng.standard_normal((3, 4, 5, 6)).astype(DTYPE)
    T = rng.standard_normal((3, 4 * 5 * 6)).astype(DTYPE)
    F = X.reshape(3, -1)
    dX_ana = T.reshape(3, 4, 5, 6)          # 伴随算子
    ok = report("flatten.", {"X": X}, {"X": dX_ana},
                lambda: float(np.sum(X.reshape(3, -1) * T)), rng=rng)
    print_rows("[Step 3] Flatten 伴随 = C-order reshape（§1.2 约定）")
    return ok, F


# --------------------------------------------------------------------------
# Step 4：MaxPool argmax 路由（§3.2(e)）
# --------------------------------------------------------------------------
def step4(rng):
    ok = True
    for tag, (kh, kw, st) in (("2x2 s2", (2, 2, 2)), ("2x2 s1重叠", (2, 2, 1)),
                              ("3x2 s2", (3, 2, 2))):
        X = rng.standard_normal((3, 2, 8, 8)).astype(DTYPE)
        Y, cache = maxpool_forward(X, kh, kw, st)
        T = rng.standard_normal(Y.shape).astype(DTYPE)
        dX = maxpool_backward(T.copy(), cache)
        ok &= report(f"pool{kh}x{kw}s{st}.", {"X": X}, {"X": dX},
                     lambda: float(np.sum(maxpool_forward(X, kh, kw, st)[0] * T)), rng=rng)
    print_rows("[Step 4] MaxPool argmax 路由（含 stride=1 重叠窗口的累加）")
    return ok


# --------------------------------------------------------------------------
# Step 5：ReLU / Inverted Dropout（§3.2 c/d）
# --------------------------------------------------------------------------
def step5(rng):
    X = rng.standard_normal((4, 6)).astype(DTYPE)
    T = rng.standard_normal((4, 6)).astype(DTYPE)
    ok = report("relu.", {"X": X}, {"X": relu_backward(T.copy(), X)},
                lambda: float(np.sum(np.maximum(X, 0.0) * T)), n_min=40, rng=rng)

    keep_p = 0.8
    _, M = dropout_forward(X, keep_p, training=True, rng=np.random.default_rng(3))
    dX = dropout_backward(T.copy(), M, keep_p)
    ok &= report(f"dropout_p{keep_p}.", {"X": X}, {"X": dX},
                 lambda: float(np.sum(dropout_forward(X, keep_p, True,
                                                      rng=np.random.default_rng(0),
                                                      mask=M)[0] * T)), n_min=40, rng=rng)
    print_rows("[Step 5] ReLU / Inverted Dropout（固定 mask，同一随机路径）")
    return ok


# --------------------------------------------------------------------------
# Step 6：BatchNorm2d 六条反向公式（§3.2(g)）—— 最容易写错，单独测
# --------------------------------------------------------------------------
def step6(rng):
    X = (rng.standard_normal((4, 3, 5, 6)) * 2.0 + 0.5).astype(DTYPE)
    gamma = rng.standard_normal(3).astype(DTYPE) + 1.0
    beta = rng.standard_normal(3).astype(DTYPE)
    rm = np.zeros(3, dtype=DTYPE)
    rv = np.ones(3, dtype=DTYPE)
    Y, cache = bn2d_forward(X, gamma, beta, rm, rv, training=True, update_running=False)
    T = rng.standard_normal(Y.shape).astype(DTYPE)
    dX, dgamma, dbeta = bn2d_backward(T.copy(), cache)

    def f():
        return float(np.sum(bn2d_forward(X, gamma, beta, rm, rv,
                                         training=True, update_running=False)[0] * T))

    ok = report("bn2d.", {"X": X, "gamma": gamma, "beta": beta},
                {"X": dX, "gamma": dgamma, "beta": dbeta}, f, n_min=40, rng=rng)
    print_rows("[Step 6] BatchNorm2d dx / dgamma / dbeta（Ioffe & Szegedy Algorithm 1）")
    return ok


# --------------------------------------------------------------------------
# Step 7 / 8：卷积 dW（im2col）与 dX（col2im **累加**）—— §3.2(f)、§3.8 风险②
# --------------------------------------------------------------------------
CONV_CASES = [
    ("k1 s1 p0", 1, 1, 0),          # §7.3 第 7 条：先用 k=1 测（无 col2im 累加）
    ("k3 s1 p1", 3, 1, 1),          # 方案 A 的产品配置（交叉验证 layers.py 未改坏）
    ("k3 s1 p0", 3, 1, 0),          # 无 padding：验证裁剪边界
    ("k3 s2 p1", 3, 2, 1),          # stride=2：验证 col2im 的空洞累加
    ("k5 s1 p0", 5, 1, 0),          # ★ 方案 B conv1 的实配（32 → 28）
    ("k5 s1 p2", 5, 1, 2),          # ★ 方案 B conv2 的实配（14 → 14，same）
    ("k5 s2 p1", 5, 2, 1),          # 5×5 + stride=2：col2im 空洞累加的加强版
]


def step78(rng, part):
    ok = True
    for tag, k, st, pd in CONV_CASES:
        X = rng.standard_normal((3, 2, 7, 7)).astype(DTYPE)
        W = rng.standard_normal((4, 2, k, k)).astype(DTYPE)
        b = rng.standard_normal(4).astype(DTYPE)
        Y, cache = conv_forward(X, W, b, st, pd)
        T = rng.standard_normal(Y.shape).astype(DTYPE)
        dX, dW, db = conv_backward(T.copy(), cache)

        def f():
            return float(np.sum(conv_forward(X, W, b, st, pd)[0] * T))

        if part == 7:
            ok &= report(f"conv[{tag}].", {"W": W, "b": b}, {"W": dW, "b": db}, f, rng=rng)
        else:
            ok &= report(f"conv[{tag}].", {"X": X}, {"X": dX}, f, n_min=30, rng=rng)
    print_rows(f"[Step {part}] 卷积 {'dW/db（im2col GEMM）' if part == 7 else 'dX（col2im 累加，最容易错）'}"
               f"　§3.2(f)")
    return ok


# --------------------------------------------------------------------------
# Step 9：整网 Modern-LeNet
# --------------------------------------------------------------------------
def net_activity(cache):
    """活动模式指纹：两段 ReLU 的导通图 + 两个 MaxPool 的 argmax 路由。

    指纹在 ±h 之间变了 ⇒ 该处存在 ReLU/Max 的不可微点，中心差分跨过去会失真（§7.3 坑 1）。
    """
    return (np.packbits((cache["V1"] > 0).ravel()).tobytes()
            + np.packbits((cache["V2"] > 0).ravel()).tobytes()
            + cache["pool1"][0].astype(np.uint8).tobytes()
            + cache["pool2"][0].astype(np.uint8).tobytes())


def pad2(X):
    """(n,1,28,28) → (n,1,32,32)：与 preprocess.Preprocessor(pad=2) 同款常数 0 填充。"""
    return np.pad(X, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")


def step9(rng, variant="B", n=4, keep_p=0.9):
    params = cnn.init_params(variant, np.random.default_rng(7), dtype=DTYPE)
    X = pad2((rng.standard_normal((n, 1, 28, 28)) * 0.8 + 0.3).astype(DTYPE))
    y = rng.integers(0, 10, size=n)
    _, c0 = cnn.forward(X, params, training=True, keep_p=keep_p,
                        rng=np.random.default_rng(11), update_running=False,
                        variant=variant)
    masks = {"dropout": c0["mask"]} if c0["mask"] is not None else None
    logits, cache = cnn.forward(X, params, training=True, keep_p=keep_p, masks=masks,
                                update_running=False, variant=variant)
    _, dlogits = softmax_cross_entropy(logits, y)
    grads = cnn.backward(dlogits, cache, params)

    def fact():
        lg, cc = cnn.forward(X, params, training=True, keep_p=keep_p, masks=masks,
                             update_running=False, variant=variant)
        return softmax_cross_entropy(lg, y)[0], net_activity(cc)

    keys = [k for k in learnable_keys(params)]
    ok = report(f"net[{variant}].", {k: params[k] for k in keys}, grads,
                None, n_min=20, rng=rng, fact=fact)
    print_rows(f"[Step 9] 整网 Ciresan-MC（{variant} 尺寸，N={n}，输入 32×32，keep_p={keep_p}，BN EMA 已暂停）")
    return ok


# --------------------------------------------------------------------------
# 三个 sanity check（§7.4）
# --------------------------------------------------------------------------
def sanity1_overfit(variant="B", n_img=64, steps=200, lr=1e-2, seed=0):
    """① 小数据过拟合：64 张真实 MNIST 图，关正则（dropout 关、wd=0），必须训到 acc=100%。"""
    tr_x, tr_y, _, _ = common.load_mnist()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tr_x), n_img, replace=False)
    X = pad2(tr_x[idx].astype(DTYPE)[:, None, :, :] / 255.0)
    yv = tr_y[idx]
    params = cnn.init_params(variant, np.random.default_rng(1), dtype=DTYPE)
    state = init_opt_state(params)
    loss = np.nan
    for _ in range(steps):
        logits, cache = cnn.forward(X, params, training=True, keep_p=1.0,
                                    rng=np.random.default_rng(2), variant=variant)
        loss, dlogits = softmax_cross_entropy(logits, yv)
        grads = cnn.backward(dlogits, cache, params)
        optimizer_step(params, grads, state, lr, weight_decay=0.0)
    pred = cnn.predict_batch(params, X, variant=variant)
    acc = float(np.mean(pred == yv))
    ok = acc >= 0.999 and np.isfinite(loss)
    print(f"    {variant} 尺寸：{n_img} 张 / {steps} step / lr={lr} → train_acc={acc:.4f}, "
          f"final_loss={loss:.2e}   {'PASS' if ok else 'FAIL'}")
    return ok


def sanity2_bn_infer(variant="B", seed=5):
    """② BN 训练/推理一致性：先训若干步让 running 统计被 EMA 填充，
    再对同一批图分别用 batch=1 与 batch=N 做 training=False forward，logits 最大差应 <1e-5。
    差得多 = 推理期没用 running 统计（§3.8 风险①）。同时断言 running 统计确实被改动过。"""
    params = cnn.init_params(variant, np.random.default_rng(seed), dtype=DTYPE)
    rng = np.random.default_rng(seed + 1)
    X = pad2((rng.standard_normal((6, 1, 28, 28)) * 0.5).astype(DTYPE))
    y = rng.integers(0, 10, size=6)
    state = init_opt_state(params)
    for _ in range(20):
        logits, cache = cnn.forward(X, params, training=True, keep_p=1.0,
                                    rng=rng, variant=variant)
        _, dlogits = softmax_cross_entropy(logits, y)
        grads = cnn.backward(dlogits, cache, params)
        optimizer_step(params, grads, state, 1e-3)

    lN, _ = cnn.forward(X, params, training=False, variant=variant)
    l1 = np.vstack([cnn.forward(X[i:i + 1], params, training=False, variant=variant)[0]
                    for i in range(len(X))])
    d = float(np.abs(lN - l1).max())
    moved = bool(np.abs(params["running_mean1"]).max() > 1e-6
                 or np.abs(params["running_var1"] - 1.0).max() > 1e-6)
    ok = d < 1e-5 and moved
    print(f"    |logits(batch={len(X)},infer) − logits(batch=1,infer)| = {d:.2e}；"
          f"running 统计已被 EMA 改动 = {moved}   {'PASS' if ok else 'FAIL'}")
    return ok


def sanity3_roundtrip(variant="B", seed=9):
    """③ 保存—加载一致性：savez 往返后 logits 逐位一致，且 running_* 全部在场
    （§3.8 风险①：running_mean/running_var 忘存会让推理期崩掉 5–20%）。"""
    params = cnn.init_params(variant, np.random.default_rng(seed), dtype=DTYPE)
    rng = np.random.default_rng(seed + 1)
    X = pad2((rng.standard_normal((5, 1, 28, 28)) * 0.5).astype(DTYPE))
    before = cnn.forward(X, params, training=False, variant=variant)[0]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp_gradcheck_roundtrip.npz")
    np.savez_compressed(p, **params)
    loaded = {k: v.astype(DTYPE) for k, v in np.load(p, allow_pickle=False).items()}
    after = cnn.forward(X, loaded, training=False, variant=variant)[0]
    d = float(np.abs(before - after).max())
    missing = [k for k in params if k not in loaded]
    os.remove(p)
    ok = (d == 0.0) and not missing
    print(f"    savez 往返后 logits 最大差 = {d:.2e}，缺失键 = {missing or '无'}   "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
def main():
    print("=" * 86)
    print("路线 03 / 方案 B「Ciresan-MC」梯度数值校验（20C5 / 40C5 + FC150，输入 32×32）")
    print("float64, h=1e-5, rel=|num−ana|/max(1,|num|+|ana|)；另给出按自身量级的严格 rel，任一 >=1e-4 即失败")
    print("BN：training=True（batch 统计）+ update_running=False（暂停 EMA，§7.3 坑 2）")
    print("=" * 86)
    rng = np.random.default_rng(20261006)
    all_ok = True

    all_ok &= step1(rng)
    all_ok &= step2(rng)
    ok, _ = step3(rng)
    all_ok &= ok
    all_ok &= step4(rng)
    all_ok &= step5(rng)
    all_ok &= step6(rng)
    all_ok &= step78(rng, 7)
    all_ok &= step78(rng, 8)
    all_ok &= step9(rng, "B")
    all_ok &= step9(rng, "Bs")

    # 文档 §4.1 逐层表之和：520 + 40 + 20,040 + 80 + 294,150 + 1,510 = 316,340
    learn, run = cnn.count_params(cnn.init_params("B", np.random.default_rng(0)))
    learn_s, run_s = cnn.count_params(cnn.init_params("Bs", np.random.default_rng(0)))
    doc_layer_sum = 520 + 40 + 20040 + 80 + 294150 + 1510
    param_ok = (learn == doc_layer_sum)
    print(f"\n[参数量核对] B: 可训练 {learn} + running {run}；Bs: 可训练 {learn_s} + running {run_s}")
    print(f"    文档 §4.1 逐层表之和 = {doc_layer_sum}（文档末行同为 316,340 ✅）"
          f"   {'PASS' if param_ok else 'FAIL'}")
    all_ok &= param_ok

    print("\n[Sanity 1] 小数据过拟合（64 张真实 MNIST 图，关正则；§7.4 ①）")
    all_ok &= sanity1_overfit("Bs")
    all_ok &= sanity1_overfit("B")
    print("[Sanity 2] BN 训练/推理一致性（batch=1 vs batch=N，均 training=False；§7.4 ②）")
    all_ok &= sanity2_bn_infer("B")
    print("[Sanity 3] 保存—加载一致性（含 running_mean/running_var；§3.8 风险①）")
    all_ok &= sanity3_roundtrip("B")

    print("\n" + "=" * 86)
    print("总判定：" + ("全部通过 ✅ 可进入冒烟测试（preprocess/augment/S 尺寸小样本）"
                        if all_ok else "存在未通过项 ❌ 禁止开跑，按 §7.3 分层顺序回查"))
    print("=" * 86)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
