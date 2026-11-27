"""EXP-03-A-05 ｜ 推理侧 TTA（K 视平均）评估脚本 —— 路线 03 / 方案 A「Modern-LeNet」。

## 这是什么

**不训练**。直接回读 A-04 已定档的权重（best ckpt @ ep18，`runs/EXP-03-A-04/model/`），
在推理侧对每张 VAL 图生成 K 个**保标签**仿射变换副本，分别前向得到 softmax，
**平均后取 argmax**。权重、μ/σ、去斜口径、划分、网络全部零改动。

## ★ 变换插在流水线的哪一环（本脚本最关键的设计）

训练样本的实际流向是 `原图 → 仿射 A → 去斜 D → 标准化`，网络见到的是 `D(A(x))`。
所以每个 TTA 视必须走 `D(A_k(x))`，即**仿射插在 ④ /255 之后、⑥ 去斜之前**（流水线第 ⑤ 位）。

**技术上更不能插在标准化之后**：标准化后背景值 = (0 − μ)/σ ≈ −0.437，不是 0；
而 `preprocess.bilinear_sample` 对越界坐标是**填 0**（不是 clip 取值）。
若在标准化域做仿射，平移出的空白区会被填成"均值灰"而非黑色 —— 训练时从未出现过的分布。

⇒ 实现：每个视 → `augment._affine_matrices` 合成矩阵 → `preprocess.warp_affine` 双线性采样
   （与训练增强**逐字复用同一份采样代码**）→ `pre.transform_stage()` 走完 ⑥⑦⑧⑨。

## ★ 两个内部一致性门禁（不通过直接抛异常，整个实验作废）

1. **基线复现**：用 `train.py` 的同一条路径 `pre.transform()` 推理 12k VAL，
   必须得到 **56 错 / val_acc 0.9953333333333333**（A-04 的 `run_summary.json` 值）。
2. **两条路径互证**：`pre.transform(u8)` 与 `pre.transform_stage(pre._to01(u8))`
   对同一批图必须给出**逐位相同**的预测。后者是本脚本每个视实际走的路径。

## 随机视的可复现性

- 随机视的参数**一次性为整批 12k 图预生成**（不是分块内现采），
  ⇒ 结果与 `--chunk` 取值无关。
- 每个配置用独立的随机流：`SeedSequence([SEED, config_index])`，
  ⇒ 单独跑某个子集配置也得到同样的视。

## 合规

仅 numpy + 标准库；不引入 sklearn / scipy / torch / cv2。
不产生任何训练样本、不引入外部数据（指南 §3 红线不触碰）；变换全部**保标签**（不做翻转，6/9 会互变）。

依赖：numpy 1.26.4（本机 `python`）。
"""

import argparse
import json
import math
import os
import time

import numpy as np

import common as C
from augment import _affine_matrices, sample_params
from cnn import build_indices, forward
from preprocess import CENTER, Preprocessor, warp_affine

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PATH = os.path.join(HERE, "split_idx.npz")
RUN_A04 = os.path.join(HERE, "runs", "EXP-03-A-04")

# 门禁值（来自 runs/EXP-03-A-04/run_summary.json，不得手改）
EXPECTED_ERR = 56
EXPECTED_ACC = 0.9953333333333333

SEED = 20241005

# 一个视 = (dr, dc, rot_deg, scale, shear)；ID 即恒等视
ID = (0.0, 0.0, 0.0, 1.0, 0.0)

_S4 = [(1.0, 0.0, 0.0, 1.0, 0.0), (-1.0, 0.0, 0.0, 1.0, 0.0),
       (0.0, 1.0, 0.0, 1.0, 0.0), (0.0, -1.0, 0.0, 1.0, 0.0)]
_S8 = [(float(dr), float(dc), 0.0, 1.0, 0.0)
       for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
_ROT5 = [(0.0, 0.0, 5.0, 1.0, 0.0), (0.0, 0.0, -5.0, 1.0, 0.0)]
_SC05 = [(0.0, 0.0, 0.0, 0.95, 0.0), (0.0, 0.0, 0.0, 1.05, 0.0)]
_SH05 = [(0.0, 0.0, 0.0, 1.0, 0.05), (0.0, 0.0, 0.0, 1.0, -0.05)]

# 训练增强的同分布（augment.py 的默认值）
FULL = dict(shift_px=2.0, rot_deg=10.0, scale=(0.9, 1.1), shear_rad=0.15)
# 半强度：检验"训练分布的整体形变对推理是否过强"
HALF = dict(shift_px=1.0, rot_deg=5.0, scale=(0.95, 1.05), shear_rad=0.075)

# (名字, 确定性视列表, 随机视个数, 随机强度)
CONFIGS = [
    ("base",         [ID],                                    0,  None),
    ("shift4",       [ID] + _S4,                              0,  None),
    ("shift8",       [ID] + _S8,                              0,  None),
    ("rot5",         [ID] + _ROT5,                            0,  None),
    ("scale05",      [ID] + _SC05,                            0,  None),
    ("shift4+rot5",  [ID] + _S4 + _ROT5,                      0,  None),
    ("full11",       [ID] + _S4 + _ROT5 + _SC05 + _SH05,      0,  None),
    ("rand8",        [ID],                                    7,  FULL),
    ("rand16",       [ID],                                    15, FULL),
    ("rand8h",       [ID],                                    7,  HALF),
]


# --------------------------------------------------------------------------
# 视的施加（与训练增强共用同一份仿射合成 + 同一份双线性采样器）
# --------------------------------------------------------------------------
def warp_views(x01, dr, dc, rot_deg, scale, shear):
    """x01: (m,28,28) float32 [0,1]；五个参数可为标量或 (m,) 数组 → (m,28,28) float32。

    与 `augment.augment_batch` 内的三步逐字等价：Sh@R@S 合成 → 取逆 → 反向采样。
    恒等视（全默认标量）**直接返回原数组**，不进采样器 —— 保证与基线逐位一致。
    """
    m = x01.shape[0]
    if (np.isscalar(dr) or np.ndim(dr) == 0) and float(dr) == 0.0 \
            and float(dc) == 0.0 and float(rot_deg) == 0.0 \
            and float(scale) == 1.0 and float(shear) == 0.0:
        return x01
    th = np.deg2rad(np.broadcast_to(np.asarray(rot_deg, dtype=np.float64), (m,)))
    sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), (m,))
    sh = np.broadcast_to(np.asarray(shear, dtype=np.float64), (m,))
    dr = np.broadcast_to(np.asarray(dr, dtype=np.float64), (m,))
    dc = np.broadcast_to(np.asarray(dc, dtype=np.float64), (m,))
    A = _affine_matrices(th, sc, sh)
    A_inv = np.linalg.inv(A)
    c0 = np.array([CENTER, CENTER], dtype=np.float64)
    # 正向 p' = A·(p − c0) + c0 + Δ ⇒ 反向 p = A⁻¹(p' − t)，t = c0 + Δ − A·c0
    t = np.stack([CENTER + dr, CENTER + dc], axis=1) - (A @ c0)
    return np.clip(warp_affine(x01, A_inv, t), 0.0, 1.0)


def softmax(L):
    z = L - L.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward_logits(X, params, bs, variant, indices):
    m = X.shape[0]
    out = np.empty((m, 10), dtype=np.float64)
    for s in range(0, m, bs):
        lg, _ = forward(X[s:s + bs], params, training=False, indices=indices,
                        variant=variant)
        out[s:s + bs] = lg
    return out


# --------------------------------------------------------------------------
# 单个配置：分块跑完所有视，累加 softmax 与 logits
# --------------------------------------------------------------------------
def run_config(pre, params, Xva_u8, det_views, rand_views, n_rand, strength,
               cfg_idx, variant, indices, chunk=2000, bs=1024):
    """rand_views: 预生成的 [(dr,dc,theta_rad,s,sh) 各长度 n] × n_rand；None 表示无随机视。"""
    n = len(Xva_u8)
    K = len(det_views) + n_rand
    sum_prob = np.zeros((n, 10), dtype=np.float64)
    sum_logit = np.zeros((n, 10), dtype=np.float64)
    t0 = time.perf_counter()

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x01 = Preprocessor._to01(Xva_u8[s:e])
        m = e - s
        for v in det_views:
            X = pre.transform_stage(warp_views(x01, *v))
            lg = forward_logits(X, params, bs, variant, indices)
            sum_prob[s:e] += softmax(lg)
            sum_logit[s:e] += lg
        for j in range(n_rand):
            dr, dc, th, sc, sh = rand_views[j]
            X = pre.transform_stage(
                warp_views(x01, dr[s:e], dc[s:e], np.rad2deg(th[s:e]), sc[s:e], sh[s:e]))
            lg = forward_logits(X, params, bs, variant, indices)
            sum_prob[s:e] += softmax(lg)
            sum_logit[s:e] += lg

    return dict(K=K,
                pred_prob=sum_prob.argmax(axis=1).astype(np.int64),
                pred_logit=sum_logit.argmax(axis=1).astype(np.int64),
                sec=time.perf_counter() - t0)


def mcnemar(pred_base, pred_new, y):
    """与 tmp/_03_a04_analysis.py 同口径：χ²（连续性修正）+ 精确二项。"""
    b = int(np.sum((pred_base != y) & (pred_new == y)))   # 基线错、新对
    c = int(np.sum((pred_base == y) & (pred_new != y)))   # 基线对、新错
    tot = b + c
    if tot == 0:
        return dict(b=b, c=c, chi2=0.0, p_one=1.0, p_two=1.0)
    chi2 = (abs(b - c) - 1) ** 2 / tot
    hi = max(b, c)
    p_one = sum(math.comb(tot, k) for k in range(hi, tot + 1)) / (2 ** tot)
    return dict(b=b, c=c, chi2=float(chi2), p_one=float(p_one),
                p_two=float(min(1.0, 2 * p_one)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="M")
    ap.add_argument("--exp-id", default="EXP-03-A-05")
    ap.add_argument("--out", default="")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--smoke", type=int, default=0, help=">0：分层抽该数量的 val 做冒烟")
    ap.add_argument("--configs", default="", help="逗号分隔的子集，默认全跑")
    args = ap.parse_args()

    run_dir = args.out or os.path.join(HERE, "runs", args.exp_id)
    os.makedirs(run_dir, exist_ok=True)
    log = C.Logger(os.path.join(run_dir, "log.txt"))
    t_start = time.perf_counter()

    # ---------------- 数据 + 划分（跨路线一致性开工即炸） ----------------
    tr_x, tr_y, _, _ = C.load_mnist()
    tr_idx, va_idx = C.load_split(SPLIT_PATH)
    C.assert_cross_route_split(tr_idx, va_idx, sink=log.log)
    if args.smoke:
        va_idx = C.subsample_stratified(va_idx, tr_y, args.smoke)
    Xva_u8, yva = tr_x[va_idx], tr_y[va_idx]
    log.log(f"数据：val {len(va_idx)}（split seed {C.SEED}）；"
            f"{'【冒烟 ' + str(args.smoke) + '】' if args.smoke else ''}")

    # ---------------- 回读 A-04 的权重与预处理（绝不 refit） ----------------
    z = np.load(os.path.join(RUN_A04, "model", "params.npz"))
    params = {k: z[k] for k in z.files}
    pre = Preprocessor.load(os.path.join(RUN_A04, "model", "preproc.npz"))
    log.log(f"回读 A-04：权重 {len(params)} 项；μ={float(pre.std.mu):.8f} σ={float(pre.std.sigma):.8f}"
            f"（回读值，未 refit）")
    indices = build_indices(args.variant)

    # ---------------- 门禁 1：基线必须复现 56 错 ----------------
    Xva = pre.transform(Xva_u8)
    lg_base = forward_logits(Xva, params, args.bs, args.variant, indices)
    pred_base_path = lg_base.argmax(axis=1).astype(np.int64)
    acc_base = float(np.mean(pred_base_path == yva))
    err_base = int(np.sum(pred_base_path != yva))
    log.log(f"【门禁 1】基线（transform 路径）：val_acc={acc_base:.6f} 错误 {err_base}/{len(yva)}")
    if not args.smoke:
        assert err_base == EXPECTED_ERR, \
            f"门禁 1 失败：基线错误 {err_base} ≠ A-04 的 {EXPECTED_ERR}，口径有问题，实验作废"
        assert abs(acc_base - EXPECTED_ACC) < 1e-9, \
            f"门禁 1 失败：基线 val_acc {acc_base} ≠ A-04 的 {EXPECTED_ACC}"
        log.log("  ✅ 与 A-04 的 56 错 / 0.995333 逐位一致")
    else:
        log.log("  ⚠ 冒烟模式：跳过门禁 1 的绝对值断言")

    # ---------------- 门禁 2：两条预处理路径必须逐位互证 ----------------
    pred_base_stage = run_config(pre, params, Xva_u8, [ID], None, 0, None, 0,
                                 args.variant, indices, chunk=args.chunk, bs=args.bs)["pred_prob"]
    same = bool(np.array_equal(pred_base_stage, pred_base_path))
    log.log(f"【门禁 2】transform(u8) vs transform_stage(_to01(u8)) 逐位一致：{same}")
    assert same, "门禁 2 失败：两条预处理路径给出不同预测，本脚本的视路径与训练路径不等价"

    # ---------------- 逐配置扫描 ----------------
    want = [c.strip() for c in args.configs.split(",") if c.strip()]
    picked = [(i, c) for i, c in enumerate(CONFIGS) if (not want or c[0] in want)]
    log.log(f"待跑配置：{[c[0] for _, c in picked]}")

    results = []
    preds = {"y_true": yva, "pred_base": pred_base_path}
    for i, (name, det_views, n_rand, strength) in picked:
        if args.smoke == 0 and name == "base":
            # base 已在门禁 2 跑过，直接复用（同一条路径、同一批图）
            res = dict(K=1, pred_prob=pred_base_stage, pred_logit=pred_base_stage, sec=0.0)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
            rand_views = None
            if n_rand:
                # 一次性为整批 n 张图预生成 ⇒ 结果与 --chunk 无关
                rand_views = [sample_params(len(Xva_u8), rng,
                                            shift_px=strength["shift_px"],
                                            rot_deg=strength["rot_deg"],
                                            scale=strength["scale"],
                                            shear_rad=strength["shear_rad"])
                              for _ in range(n_rand)]
            res = run_config(pre, params, Xva_u8, det_views, rand_views, n_rand,
                             strength, i, args.variant, indices,
                             chunk=args.chunk, bs=args.bs)
        row = dict(name=name, K=int(res["K"]),
                   n_val=int(len(yva)),
                   acc_prob=float(np.mean(res["pred_prob"] == yva)),
                   err_prob=int(np.sum(res["pred_prob"] != yva)),
                   acc_logit=float(np.mean(res["pred_logit"] == yva)),
                   err_logit=int(np.sum(res["pred_logit"] != yva)),
                   sec=float(res["sec"]))
        row.update({("mc_" + k): v for k, v in
                    mcnemar(pred_base_path, res["pred_prob"], yva).items()})
        row["mc_logit"] = mcnemar(pred_base_path, res["pred_logit"], yva)
        results.append(row)
        preds["pred_" + name] = res["pred_prob"]
        preds["predlogit_" + name] = res["pred_logit"]
        log.log(f"{name:14s} K={row['K']:2d} acc_prob={row['acc_prob']:.6f} "
                f"错 {row['err_prob']:3d}（净 {err_base - row['err_prob']:+d}）"
                f" | b={row['mc_b']} c={row['mc_c']} chi2={row['mc_chi2']:.3f} "
                f"p_two={row['mc_p_two']:.3g} | {row['sec']:.1f}s")

    # ---------------- 落盘 ----------------
    n_test = max(len(results) - 1, 1)   # base 不算检验
    alpha = 0.05 / n_test
    meta = dict(
        exp_id=args.exp_id, route="03", scheme="A", variant=args.variant,
        level="L1", change_point="推理侧 TTA（K 视平均）；训练侧零改动、零重训",
        seed=SEED, split_seed=C.SEED, split="48k/12k",
        n_val=int(len(yva)), smoke=args.smoke,
        base_from="runs/EXP-03-A-04/model（best ckpt @ ep18）",
        base_val_acc=acc_base, base_err=err_base,
        base_reproduced=bool(err_base == EXPECTED_ERR and abs(acc_base - EXPECTED_ACC) < 1e-9),
        agg_primary="prob（mean of softmax）", agg_secondary="logit（mean of logits）",
        n_tests=n_test, bonferroni_alpha=alpha,
        resolvable_images=8.5, repairable_ceiling=18,
        chunk=args.chunk, bs=args.bs,
        total_sec=time.perf_counter() - t_start, peak_mem_mb=C.peak_mem_mb(),
        results=results,
    )
    C.dump_json(os.path.join(run_dir, "tta_results.json"), meta)

    with open(os.path.join(run_dir, "tta_results.csv"), "w", newline="", encoding="utf-8") as f:
        f.write("name,K,acc_prob,err_prob,net_gain,acc_logit,err_logit,"
                "mc_b,mc_c,mc_chi2,mc_p_two,sec\n")
        for r in results:
            f.write(f"{r['name']},{r['K']},{r['acc_prob']:.6f},{r['err_prob']},"
                    f"{err_base - r['err_prob']},{r['acc_logit']:.6f},{r['err_logit']},"
                    f"{r['mc_b']},{r['mc_c']},{r['mc_chi2']:.4f},{r['mc_p_two']:.6g},"
                    f"{r['sec']:.1f}\n")

    np.savez(os.path.join(run_dir, "tta_preds.npz"), **preds)

    # ---------------- 汇总判据 ----------------
    log.log("\n【判据】")
    log.log(f"  多重比较：{n_test} 个配置与基线比较，Bonferroni α={alpha:.4g}（χ² 临界≈7.879）")
    log.log(f"  可分辨下限 8.5 张；可修复上界 18 张（七方案全错 18 张）")
    cands = [r for r in results if r["name"] != "base"]
    best = min(cands, key=lambda r: r["err_prob"]) if cands else None
    if best:
        log.log(f"  最优配置：{best['name']}（K={best['K']}）错 {best['err_prob']} "
                f"（净 {err_base - best['err_prob']:+d}），χ²={best['mc_chi2']:.3f} "
                f"p_two={best['mc_p_two']:.3g}")
        log.log(f"  是否过 Bonferroni：{'是' if best['mc_p_two'] < alpha else '否'}"
                f"；净增益是否 ≥8.5 张：{'是' if (err_base - best['err_prob']) >= 8.5 else '否'}"
                f"；是否 ≤18 张：{'是' if (err_base - best['err_prob']) <= 18 else '否'}")
    log.log(f"总耗时 {time.perf_counter() - t_start:.1f} s，峰值 {C.peak_mem_mb():.0f} MB")
    log.close()


if __name__ == "__main__":
    main()
