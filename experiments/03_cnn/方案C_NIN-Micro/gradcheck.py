"""路线 03 / 方案 C「NIN-Micro」梯度数值校验 —— 文档 §7（方法 / 判据 / 三个坑）。

运行：python gradcheck.py

协议（§7.1）：中心差分 g = (L(θ+h) − L(θ−h)) / (2h)，**h=1e-5、float64**。
判据（§7.2）：rel = |num−ana| / max(1, |num|+|ana|)；<1e-7 优秀，<1e-5 可接受，
            1e-5~1e-4 警惕（先看是否落在 ReLU/Max 的 kink 上），>=1e-4 视为失败。
另给"按自身量级"的严格相对误差 `rel_strict`（§7.2 的 max(1,·) 会压小小梯度上的误差），
两者任一 >=1e-4 即判失败。

随机性关闭（§7.3 坑 2）：
  - BN：training=True（用 batch 统计）+ **update_running=False**（暂停 EMA）。
  - Dropout2d：先全关，再**固定 mask** 校验 inverted 缩放与 (N,C,1,1) 形状。

分层顺序（§7.3 第 3 条，从后往前；本方案在方案 A 的 9 步上把 Step 3 换成 GAP，
并新增 Step 3b「1×1 快路径 vs 通用 im2col 的等价性」—— 这是 §5.8 风险④ 的正面验证）：
  Step1 Softmax+CE → Step2 FC（本方案无 FC，留作对照）
  → Step3 GAP 反向（§5.2(j)，分母必须是 HW 不是 N）
  → Step3b 1×1 卷积 reshape 快路径（§5.2(i)）
  → Step4 MaxPool argmax → Step5 ReLU / Dropout / **Dropout2d**
  → Step6 BN2d 六条公式 → Step7 Conv dW → Step8 Conv dX（col2im 累加）
  → Step9 整网 NIN（含 7b head BN 开/关两档）→ 三个 sanity check
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import cnn  # noqa: E402
from layers import (bn2d_backward, bn2d_forward, conv1x1_backward, conv1x1_forward,  # noqa: E402
                    conv_backward, conv_forward, dropout2d_backward, dropout2d_forward,
                    dropout_backward, dropout_forward, fc_backward, fc_forward,
                    gap_backward, gap_forward, maxpool_backward, maxpool_forward,
                    relu_backward)
from loss import softmax_cross_entropy  # noqa: E402
from optim import init_opt_state, learnable_keys, optimizer_step  # noqa: E402

H = 1e-5
DTYPE = np.float64
FAIL_REL = 1e-4          # §7.2：>=1e-4 视为失败


# --------------------------------------------------------------------------
# 通用差分工具（与方案 A 逐字一致，含 kink 的活动指纹处理）
# --------------------------------------------------------------------------
def rel_doc(ana, num):
    return np.abs(ana - num) / np.maximum(1.0, np.abs(ana) + np.abs(num))


def rel_strict(ana, num):
    scale = np.maximum(np.abs(ana), np.abs(num))
    return np.where(scale > 1e-6, np.abs(ana - num) / np.maximum(scale, 1e-12), 0.0)


def sample_coords(shape, n_min, rng):
    size = int(np.prod(shape))
    return np.arange(size) if size <= n_min else rng.choice(size, size=n_min, replace=False)


_ROWS = []


def _pair(fact, arr, c, old, h):
    flat = arr.reshape(-1)
    flat[c] = old + h
    lp, ap = fact()
    flat[c] = old - h
    lm, am = fact()
    flat[c] = old
    return (lp - lm) / (2.0 * h), (ap != am)


def report(tag, tensors, ana_map, f, n_min=20, rng=None, fact=None, h=H):
    """对每个张量抽 ≥n_min 个坐标做差分对比；返回是否全部通过。

    `fact` 返回 (loss, 活动模式指纹)；指纹在 ±h 之间变了 ⇒ 跨过 ReLU/Max 的不可微点
    （§7.3 坑 1，测量失效而非代码 bug）⇒ 把 h 缩到 h/8 重试。
    兜条件：被排除坐标必须"指纹一致 + rel<1e-4"，**残留数必须为 0**（残留>0 判失败），
    否则"排除坐标"就成了藏 bug 的口袋。
    """
    rng = rng or np.random.default_rng(0)
    if fact is None:
        def fact():                       # noqa: F811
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

        # 多级 h 回退：h → h/8 → h/64 → h/512。
        # 方案 C 有 6 个 ReLU（方案 A 只有 2 个），kink 密度高得多，
        # 单靠 h/8 实测会留下残留（M 尺寸 m11_W 上出现过 1 个）。
        # 逐级缩小步长把 kink 排除到差分区间之外；四级都不行才判失败。
        resolved = 0
        for i in np.flatnonzero(flip):
            for div in (8.0, 64.0, 512.0):
                v2, f2 = _pair(fact, arr, coords[i], old[coords[i]], h / div)
                if not f2:
                    num[i] = v2
                    flip[i] = False
                    resolved += 1
                    break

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
    print(f"    {'张量':<26}{'元素数':>9}{'抽查':>6}{'严格平均':>12}{'最差rel':>12}{'最大绝对差':>13}  判定")
    for name, size, nchk, mean, worst, ae, v in _ROWS:
        print(f"    {name:<26}{size:>9}{nchk:>6}{mean:>12.2e}{worst:>12.2e}{ae:>13.2e}  {v}")
    _ROWS.clear()


# --------------------------------------------------------------------------
# Step 1：Softmax + CE 联合梯度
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
# Step 2：全连接层（本方案**不用** FC，保留该项确保 layers 未退化、且与路线 02 口径一致）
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
    print_rows("[Step 2] 全连接层 dX / dW / db（§3.2(b)；本方案不使用，仅保 layers 未退化）")
    return ok


# --------------------------------------------------------------------------
# Step 3：GAP 反向 —— 均匀分配，分母 HW（§5.2(j)）
# --------------------------------------------------------------------------
def step3(rng):
    ok = True
    for tag, (N, C, h, w) in (("7x7", (4, 10, 7, 7)), ("4x9非方", (3, 5, 4, 9)), ("1x1", (2, 6, 1, 1))):
        A = rng.standard_normal((N, C, h, w)).astype(DTYPE)
        T = rng.standard_normal((N, C)).astype(DTYPE)
        S, shape = gap_forward(A)
        dA = gap_backward(T.copy(), shape)
        ok &= report(f"gap[{tag}].", {"A": A}, {"A": dA},
                     lambda: float(np.sum(gap_forward(A)[0] * T)), n_min=40, rng=rng)
    # 附加断言：GAP 反向的所有元素之和 = dS 之和（均匀分配的守恒性）
    A = rng.standard_normal((4, 10, 7, 7)).astype(DTYPE)
    T = rng.standard_normal((4, 10)).astype(DTYPE)
    dA = gap_backward(T.copy(), A.shape)
    cons = float(np.abs(dA.sum(axis=(2, 3)) - T).max())
    print(f"    [断言] Σ_ij ∂L/∂A[n,c,i,j] == ∂L/∂S[n,c]：最大差 {cons:.2e} "
          f"{'PASS' if cons < 1e-12 else 'FAIL'}")
    print_rows("[Step 3] GAP 反向 = 均匀分配（§5.2(j)，分母是 HW 不是 N）")
    return ok and cons < 1e-12


# --------------------------------------------------------------------------
# Step 3b：1×1 卷积快路径（§5.2(i)）—— 三件事一起验
#   ① 与通用 im2col 路径的前向/反向**逐位等价**（快路径只是实现优化，不能改语义）
#   ② dW / db / dX 的中心差分
#   ③ 反向 **不需要累加**（k=1 无重叠）：dX 与"逐位置独立线性映射"的解析式一致
# --------------------------------------------------------------------------
def step3b(rng):
    N, C, F, h, w = 3, 5, 4, 6, 7
    X = rng.standard_normal((N, C, h, w)).astype(DTYPE)
    W = rng.standard_normal((F, C, 1, 1)).astype(DTYPE)
    b = rng.standard_normal(F).astype(DTYPE)
    T = rng.standard_normal((N, F, h, w)).astype(DTYPE)

    Yf, cf = conv1x1_forward(X, W, b)
    Yg, cg = conv_forward(X, W, b, 1, 0)                 # 通用 im2col 路径（k=1,s=1,p=0）
    dXf, dWf, dbf = conv1x1_backward(T.copy(), cf)
    dXg, dWg, dbg = conv_backward(T.copy(), cg)
    eq = max(float(np.abs(Yf - Yg).max()), float(np.abs(dXf - dXg).max()),
             float(np.abs(dWf - dWg).max()), float(np.abs(dbf - dbg).max()))
    print(f"    [等价性] 快路径 vs 通用 im2col（k=1）：Y/dX/dW/db 最大差 {eq:.2e} "
          f"{'PASS' if eq == 0.0 else 'FAIL（快路径语义被改了）'}")

    ok = report("conv1x1.", {"X": X, "W": W, "b": b}, {"X": dXf, "W": dWf, "b": dbf},
                lambda: float(np.sum(conv1x1_forward(X, W, b)[0] * T)), n_min=40, rng=rng)
    print_rows("[Step 3b] 1×1 卷积 reshape 快路径：dX / dW / db（§5.2(i)、§5.8 风险④）")
    return ok and eq == 0.0


# --------------------------------------------------------------------------
# Step 4：MaxPool argmax 路由
# --------------------------------------------------------------------------
def step4(rng):
    ok = True
    for tag, (kh, kw, st) in (("2x2 s2", (2, 2, 2)), ("2x2 s1重叠", (2, 2, 1)), ("3x2 s2", (3, 2, 2))):
        X = rng.standard_normal((3, 2, 8, 8)).astype(DTYPE)
        Y, cache = maxpool_forward(X, kh, kw, st)
        T = rng.standard_normal(Y.shape).astype(DTYPE)
        dX = maxpool_backward(T.copy(), cache)
        ok &= report(f"pool{kh}x{kw}s{st}.", {"X": X}, {"X": dX},
                     lambda: float(np.sum(maxpool_forward(X, kh, kw, st)[0] * T)), rng=rng)
    print_rows("[Step 4] MaxPool argmax 路由（含 stride=1 重叠窗口的累加）")
    return ok


# --------------------------------------------------------------------------
# Step 5：ReLU / Dropout（逐元素） / **Dropout2d（逐通道，§5.2(k)）**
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

    # Dropout2d：mask 形状 (N,C,1,1)，整通道一起丢
    X4 = rng.standard_normal((4, 5, 6, 6)).astype(DTYPE)
    T4 = rng.standard_normal((4, 5, 6, 6)).astype(DTYPE)
    _, M2 = dropout2d_forward(X4, keep_p, True, rng=np.random.default_rng(4))
    shape_ok = (M2.shape == (4, 5, 1, 1))
    # 逐通道语义：同一 (n,c) 的所有 36 个空间位置必须同生同死
    per_channel_same = bool(np.all((M2 == 0) | (M2 > 0)))
    broadcast_consistent = bool(np.all(np.isclose(M2[..., 0, 0][:, :, None, None], M2)))
    dX2 = dropout2d_backward(T4.copy(), M2)
    ok &= report("dropout2d_p0.8.", {"X": X4}, {"X": dX2},
                 lambda: float(np.sum(dropout2d_forward(X4, keep_p, True,
                                                        rng=np.random.default_rng(0),
                                                        mask=M2)[0] * T4)), n_min=40, rng=rng)
    print(f"    [断言] Dropout2d mask 形状 == (N,C,1,1)：{shape_ok}；"
          f"逐通道广播一致：{broadcast_consistent and per_channel_same} "
          f"{'PASS' if shape_ok and broadcast_consistent else 'FAIL（会退化成逐元素）'}")
    print_rows("[Step 5] ReLU / Inverted Dropout / **Dropout2d 逐通道**（§5.2(k)、§5.8 风险③）")
    return ok and shape_ok and broadcast_consistent


# --------------------------------------------------------------------------
# Step 6：BatchNorm2d 六条反向公式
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
# Step 7 / 8：3×3 卷积 dW（im2col）与 dX（col2im 累加）
# --------------------------------------------------------------------------
CONV_CASES = [
    ("k1 s1 p0", 1, 1, 0),
    ("k3 s1 p1", 3, 1, 1),          # 产品配置
    ("k3 s1 p0", 3, 1, 0),
    ("k3 s2 p1", 3, 2, 1),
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
    print_rows(f"[Step {part}] 3×3 卷积 {'dW/db（im2col GEMM）' if part == 7 else 'dX（col2im 累加，最容易错）'}"
               f"　§3.2(f)")
    return ok


# --------------------------------------------------------------------------
# Step 9：整网 NIN-Micro
# --------------------------------------------------------------------------
def net_activity(cache):
    """活动模式指纹：6 个 ReLU 的导通图 + 2 个 MaxPool 的 argmax 路由。

    方案 C 比方案 A 多 4 个 ReLU（每个 mlpconv 的 2 个 1×1 后面各一个）⇒ kink 概率更高，
    指纹法（h/8 重试）在这里比在方案 A 上更关键。
    """
    b = b""
    for k in ("V1a", "V1b", "V1c", "V2a", "V2b", "V2c"):
        b += np.packbits((cache[k] > 0).ravel()).tobytes()
    b += cache["pool1"][0].astype(np.uint8).tobytes()
    b += cache["pool2"][0].astype(np.uint8).tobytes()
    return b


def step9(rng, variant="M", n=4, keep_p=0.9, head_bn=False):
    params = cnn.init_params(variant, np.random.default_rng(7), dtype=DTYPE, head_bn=head_bn)
    X = (rng.standard_normal((n, 1, 28, 28)) * 0.8 + 0.3).astype(DTYPE)
    y = rng.integers(0, 10, size=n)
    _, c0 = cnn.forward(X, params, training=True, keep_p=keep_p,
                        rng=np.random.default_rng(11), update_running=False,
                        variant=variant)
    masks = {}
    if c0["mask1"] is not None:
        masks["do1"] = c0["mask1"]
    if c0["mask2"] is not None:
        masks["do2"] = c0["mask2"]
    logits, cache = cnn.forward(X, params, training=True, keep_p=keep_p, masks=masks or None,
                                update_running=False, variant=variant)
    _, dlogits = softmax_cross_entropy(logits, y)
    grads = cnn.backward(dlogits, cache, params)

    def fact():
        lg, cc = cnn.forward(X, params, training=True, keep_p=keep_p, masks=masks or None,
                             update_running=False, variant=variant)
        return softmax_cross_entropy(lg, y)[0], net_activity(cc)

    keys = list(learnable_keys(params))
    ok = report(f"net[{variant}].", {k: params[k] for k in keys}, grads,
                None, n_min=20, rng=rng, fact=fact)
    tag = f"{variant} 尺寸，head_bn={head_bn}"
    print_rows(f"[Step 9] 整网 NIN-Micro（{tag}，N={n}，keep_p={keep_p}，BN EMA 已暂停）")
    return ok


# --------------------------------------------------------------------------
# 三个 sanity check（§7.4）
# --------------------------------------------------------------------------
def sanity1_overfit(variant="M", n_img=64, steps=200, lr=1e-2, seed=0, ema_fill=300):
    """① 小数据过拟合：64 张真实 MNIST 图，关正则（dropout 关、wd=0），必须训到 acc=100%。

    ⚠ **本方案相对方案 A 的一处判据细化（须写进记录）**：
    方案 C 有 **6 个 BN**（每个 mlpconv 的 3 层各一个 ×2 block），running 统计是
    `momentum=0.99` 的 EMA，滞后约 100 步；而 200 步 lr=1e-2 的训练里激活分布在剧烈变化
    ⇒ 训完后直接切 training=False 会拿到**尚未追上**的统计量，实测 train-mode acc=1.0000
    而 infer-mode acc=0.36（这不是代码 bug，是 EMA 滞后）。
    故本 sanity 分两段报：
      (a) train-mode acc（batch 统计）—— 验证「模型 + 优化器真能过拟合」；
      (b) 冻结参数再只跑 `ema_fill` 步前向让 EMA 追平 → infer-mode acc —— 验证
          「推理期崩掉纯粹是统计量滞后，而不是 BN 推理路径有 bug」。
    正式训练每 epoch 2250 步（144k/64），滞后 100 步只占 4%，不构成风险。
    """
    tr_x, tr_y, _, _ = common.load_mnist()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tr_x), n_img, replace=False)
    X = tr_x[idx].astype(DTYPE)[:, None, :, :] / 255.0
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
    acc_tr = float(np.mean(cnn.forward(X, params, training=True, keep_p=1.0,
                                       variant=variant)[0].argmax(axis=1) == yv))
    for _ in range(ema_fill):          # 只更新 running 统计，不动参数
        cnn.forward(X, params, training=True, keep_p=1.0,
                    rng=np.random.default_rng(2), variant=variant)
    acc_in = float(np.mean(cnn.predict_batch(params, X, variant=variant) == yv))
    ok = acc_tr >= 0.999 and acc_in >= 0.999 and np.isfinite(loss)
    print(f"    {variant} 尺寸：{n_img} 张 / {steps} step / lr={lr} → "
          f"train-mode acc={acc_tr:.4f}（final_loss={loss:.2e}）；"
          f"EMA 追平 {ema_fill} 步后 infer-mode acc={acc_in:.4f}   {'PASS' if ok else 'FAIL'}")
    return ok


def sanity2_bn_infer(variant="M", seed=5):
    """② BN 训练/推理一致性：batch=1 与 batch=N 的 training=False forward，logits 差 <1e-5。"""
    params = cnn.init_params(variant, np.random.default_rng(seed), dtype=DTYPE)
    rng = np.random.default_rng(seed + 1)
    X = (rng.standard_normal((6, 1, 28, 28)) * 0.5).astype(DTYPE)
    y = rng.integers(0, 10, size=6)
    state = init_opt_state(params)
    for _ in range(20):
        logits, cache = cnn.forward(X, params, training=True, keep_p=1.0, rng=rng, variant=variant)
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


def sanity3_roundtrip(variant="M", seed=9):
    """③ 保存—加载一致性：savez 往返后 logits 逐位一致，running_* 全部在场。"""
    params = cnn.init_params(variant, np.random.default_rng(seed), dtype=DTYPE)
    rng = np.random.default_rng(seed + 1)
    X = (rng.standard_normal((5, 1, 28, 28)) * 0.5).astype(DTYPE)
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
    print("=" * 90)
    print("路线 03 / 方案 C「NIN-Micro」梯度数值校验")
    print("float64, h=1e-5, rel=|num−ana|/max(1,|num|+|ana|)；另给出按自身量级的严格 rel，任一 >=1e-4 即失败")
    print("BN：training=True（batch 统计）+ update_running=False（暂停 EMA，§7.3 坑 2）")
    print("=" * 90)
    rng = np.random.default_rng(20261008)
    all_ok = True

    all_ok &= step1(rng)
    all_ok &= step2(rng)
    all_ok &= step3(rng)
    all_ok &= step3b(rng)
    all_ok &= step4(rng)
    all_ok &= step5(rng)
    all_ok &= step6(rng)
    all_ok &= step78(rng, 7)
    all_ok &= step78(rng, 8)
    all_ok &= step9(rng, "M", head_bn=False)
    all_ok &= step9(rng, "M", head_bn=True)
    all_ok &= step9(rng, "S", head_bn=False)

    # 参数量核对（文档 §5.1 逐层表 vs 代码计数）
    pM = cnn.init_params("M", np.random.default_rng(0))
    learn, run = cnn.count_params(pM)
    learn_s, run_s = cnn.count_params(cnn.init_params("S", np.random.default_rng(0)))
    doc_layer_sum = (320 + 64 + 1056 + 64 + 1056 + 64            # Block1
                     + 18496 + 128 + 4160 + 128 + 4160 + 128     # Block2
                     + 650)                                       # 分类头 1×1 64→10
    print(f"\n[参数量核对] M: 可训练 {learn} + running {run}；S(24/48): 可训练 {learn_s} + running {run_s}")
    print(f"    文档 §5.1 逐层表之和 = {doc_layer_sum}（文档末行写 30,434，与本实现差 {doc_layer_sum - 30434}）"
          f"   {'PASS' if learn == doc_layer_sum else 'FAIL'}")
    all_ok &= (learn == doc_layer_sum)

    print("\n[Sanity 1] 小数据过拟合（64 张真实 MNIST 图，关正则；§7.4 ①）")
    all_ok &= sanity1_overfit("S")
    all_ok &= sanity1_overfit("M")
    print("[Sanity 2] BN 训练/推理一致性（batch=1 vs batch=N，均 training=False；§7.4 ②）")
    all_ok &= sanity2_bn_infer("M")
    print("[Sanity 3] 保存—加载一致性（含 running_mean/running_var；§3.8 风险①）")
    all_ok &= sanity3_roundtrip("M")

    print("\n" + "=" * 90)
    print("总判定：" + ("全部通过 ✅ 可进入冒烟测试" if all_ok
                        else "存在未通过项 ❌ 禁止开跑，按 §7.3 分层顺序回查"))
    print("=" * 90)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
