"""路线 05 / 方案 A「HOG + 几何特征 → PCA-200 → 自实现多类线性 SVM（Pegasos）」训练脚本。

用法（在项目规范 §2 的门禁与冒烟之后再跑全量）：

    python train.py --exp-id EXP-05-A-SMOKE --smoke           # 冒烟：小样本
    python train.py --exp-id EXP-05-A-03                      # L0 定档（文档 §7 默认超参）

端到端链路（文档 §6.1）：

    MNIST 60k → 分层划分 48k/12k（seed 20241005，跨路线逐位断言）
      → P0 预处理（极性/裁剪/缩放20/质心居中/去斜/÷255）              [缓存 L0]
      → 仿射增强 ×4（仅 train，P0 之后、特征之前，单样本独立抽 2 种）  [流式，不落盘]
      → 特征 HOG324 + 投影112 + zoning69 + 矩10 = 515                 [缓存 L1，memmap]
      → z-score → PCA-200 → 逐样本 L2（三者只在 train 上拟合）        [缓存 L2]
      → Pegasos 多类 hinge SVM（λ=1e-4，20 ep，B=512）
      → 12k VAL 评估：val_acc / 混淆矩阵 / 错例 / 曲线

依赖：numpy 1.26.4 + matplotlib（白名单内，只用于画损失曲线）。无 sklearn / scipy / torch / cv2。
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

import common as C
import features as F
import pipeline as P
import preprocess as PP
from svm import PegasosSVM

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
RUNS = os.path.join(HERE, "runs")

AUG_SEED = 20241005      # 增强采样的随机流（与主划分同 seed，写进记录）
SVM_SEED = 20241005      # Pegasos 洗牌的随机流

# ⚠ 特征行的**布局版本**。v1 = 「每块 [原图, aug0..aug3] 交错」，v2 = 「[全部原图, 全部aug0, ...]」。
# v1 与 `np.tile(y, 1+mult)` 的标签顺序不一致 ⇒ 48000/4096 = 12 块时标签整体错位
# （冒烟只有 1 块，恰好对齐，所以冒烟看不出来）。改布局必须同时改这个版本号，让旧缓存失效。
LAYOUT = "v2"


# --------------------------------------------------------------------------
# 配置 → 缓存键（文档 §12.3：缓存键必须包含所有影响输出的超参）
# --------------------------------------------------------------------------
def cache_key(cfg):
    s = "|".join([
        LAYOUT, str(cfg.get("seed")), str(cfg.get("deskew_on")), str(cfg.get("center_on")),
        str(cfg.get("crop_on")), str(cfg.get("deskew_mode")), str(cfg.get("deskew_clip")),
        str(cfg.get("aug_mult")), str(cfg.get("aug_seed")),
        ",".join(cfg.get("parts", F.PARTS)), str(cfg.get("n_train")),
        str(cfg.get("pca_on")), str(cfg.get("pca_k")),
    ])
    return hashlib.md5(s.encode()).hexdigest()[:12]


def default_cfg():
    """文档 §7.3 / §7.5 / §7.6 的默认（L0 定档）配置。"""
    return dict(
        seed=C.SEED,
        deskew_on=True, center_on=True, crop_on=True,
        deskew_mode="horizontal", deskew_clip=PP.DESKEW_CLIP_RAD,
        aug_mult=4, aug_seed=AUG_SEED, aug_block=4096,
        parts=list(F.PARTS), pca_k=200, pca_on=True, l2=True,
        lam=1e-4, epochs=20, batch=512, schedule="pegasos", delta=1.0,
        svm_seed=SVM_SEED, n_train=None, n_val=None,
    )


# --------------------------------------------------------------------------
# 数据 → P0
# --------------------------------------------------------------------------
def load_split(cfg, log):
    tr_x, tr_y, te_x, te_y = C.load_mnist()
    tr_idx, va_idx = C.stratified_split(tr_y, seed=cfg["seed"])
    C.assert_cross_route_split(tr_idx, va_idx, sink=log)
    np.savez(os.path.join(HERE, "split_idx.npz"), train_idx=tr_idx, val_idx=va_idx,
             seed=np.int64(cfg["seed"]))
    if cfg["n_train"]:
        tr_idx = C.subsample_stratified(tr_idx, tr_y, cfg["n_train"], seed=cfg["seed"])
    if cfg["n_val"]:
        va_idx = C.subsample_stratified(va_idx, tr_y, cfg["n_val"], seed=cfg["seed"])
    return tr_x, tr_y, tr_idx, va_idx


def get_p0(tr_x, tr_y, tr_idx, va_idx, cfg, log):
    """P0（带 L0 缓存）。返回 (x_train01, y_train, x_val01, y_val, stats)。"""
    os.makedirs(CACHE, exist_ok=True)
    key = "p0_" + cache_key(cfg)
    f_tr = os.path.join(CACHE, f"{key}_tr.npy")
    f_va = os.path.join(CACHE, f"{key}_va.npy")
    f_st = os.path.join(CACHE, f"{key}_stats.json")
    if os.path.exists(f_tr) and os.path.exists(f_va) and os.path.exists(f_st):
        log(f"  [cache hit] P0 {key}")
        with open(f_st, encoding="utf-8") as fh:
            return (np.load(f_tr), tr_y[tr_idx], np.load(f_va), tr_y[va_idx], json.load(fh))
    t0 = time.perf_counter()
    stats = {}
    n = len(tr_idx)
    out = np.empty((n, 28, 28), np.float32)
    blk = 8192
    for s in range(0, n, blk):
        e = min(s + blk, n)
        out[s:e] = PP.p0(tr_x[tr_idx[s:e]], deskew_on=cfg["deskew_on"],
                         center_on=cfg["center_on"], crop_on=cfg["crop_on"],
                         deskew_mode=cfg["deskew_mode"], deskew_clip=cfg["deskew_clip"],
                         stats=stats if s == 0 else None)
    x_val = PP.p0(tr_x[va_idx], deskew_on=cfg["deskew_on"], center_on=cfg["center_on"],
                  crop_on=cfg["crop_on"], deskew_mode=cfg["deskew_mode"],
                  deskew_clip=cfg["deskew_clip"])
    stats["p0_sec"] = time.perf_counter() - t0
    np.save(f_tr, out)
    np.save(f_va, x_val)
    with open(f_st, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    log(f"  P0 完成 {time.perf_counter() - t0:.1f}s → {key}")
    return out, tr_y[tr_idx], x_val, tr_y[va_idx], stats


# --------------------------------------------------------------------------
# 增强 + 特征（流式：增强结果不落盘，特征直接写 memmap）
# --------------------------------------------------------------------------
def build_features(x_tr01, y_tr, x_val01, y_val, cfg, run_dir, log):
    """返回 (feat_train(mmap), y_aug, feat_val, meta)。

    **行布局（LAYOUT="v2"）**：`[全部原图 | 全部 aug0 | 全部 aug1 | ...]`，
    与 `y_aug = np.tile(y_tr, 1+mult)` 严格对应。

    ⚠ 教训（本项目第 4 次栽在"分块写入顺序"上）：v1 用「每块 [原图, aug0..aug3] 交错」的布局，
    冒烟只有 1 块时与 tile 恰好一致，全量 12 块时**标签整体错位** ⇒ val_acc 0.146（低于随机）。
    ⇒ 纪律：**标签必须与特征在同一个循环里生成 / 或布局与 tile 严格对应**，
      并在跑完立刻做「最近邻对齐自检」（见 `check_alignment`），不能只靠"冒烟看着对"。
    """
    os.makedirs(CACHE, exist_ok=True)
    key = "feat_" + cache_key(cfg)
    f_tr = os.path.join(CACHE, f"{key}_tr.npy")
    f_va = os.path.join(CACHE, f"{key}_va.npy")
    f_me = os.path.join(CACHE, f"{key}_meta.json")
    parts = list(cfg["parts"])
    mult = int(cfg["aug_mult"])
    n = x_tr01.shape[0]
    if os.path.exists(f_tr) and os.path.exists(f_va) and os.path.exists(f_me):
        log(f"  [cache hit] 特征 {key}")
        with open(f_me, encoding="utf-8") as fh:
            meta = json.load(fh)
        ft = np.load(f_tr, mmap_mode="r")
        return ft, np.tile(y_tr.astype(np.int64), 1 + mult), np.load(f_va), meta

    import augment as A
    D = sum(F.DIMS[p] for p in parts)
    N_aug = n * (1 + mult)
    log(f"  抽取特征：{n} 原图 ×(1+{mult}) = {N_aug} 样本，D={D}（parts={parts}），布局 {LAYOUT}")
    mm = np.lib.format.open_memmap(f_tr, mode="w+", dtype=np.float32, shape=(N_aug, D))
    rng = np.random.default_rng(cfg["aug_seed"])
    t0 = time.perf_counter()
    blk = int(cfg["aug_block"])
    # v2：原图占 [0, n)，第 m 份增强占 [n*(m+1), n*(m+2))
    F.extract(x_tr01, parts=parts, block=blk, out=mm[0:n])
    for s in range(0, n, blk):
        e = min(s + blk, n)
        b = e - s
        if mult > 0:
            aug, _ = A.augment_chunk(x_tr01[s:e], rng, mult=mult)
            for m in range(mult):
                F.extract(aug[m * b:(m + 1) * b], parts=parts, block=blk,
                          out=mm[n * (m + 1) + s: n * (m + 1) + e])
        log(f"    特征 {(e) * (1 + mult)}/{N_aug}  ({time.perf_counter() - t0:.1f}s)")
    mm.flush()
    del mm

    fv = F.extract(x_val01, parts=parts, block=blk)
    np.save(f_va, fv)
    y_aug = np.tile(y_tr.astype(np.int64), 1 + mult)
    meta = dict(key=key, layout=LAYOUT, parts=parts, D=D, n_orig=int(n), mult=mult,
                n_aug=int(N_aug), feat_sec=time.perf_counter() - t0,
                cfg={k: str(v) for k, v in cfg.items()})
    with open(f_me, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    log(f"  特征完成 {meta['feat_sec']:.1f}s（{N_aug}×{D}）")
    return np.load(f_tr, mmap_mode="r"), y_aug, fv, meta


def check_alignment(feat_tr, y_aug, n_orig, mult, y_orig, log, n_probe=600):
    """**对齐自检**（本项目 v1 布局 bug 的专用门禁）。

    对抽样出的增强行，在全部原图行 [0,n) 里找 1-NN，断言 **1-NN 的标签 == y_aug[该行]**，
    一致率须 ≥ 0.90。布局与 `np.tile` 错开时一致率会掉到随机水平（≈0.10），信号极明显。

    不用"最近邻必须命中自己的原图"：同数字的另一个样本常常更近，会假报警（实测 13/128）。
    """
    if mult <= 0:
        return True
    rng = np.random.default_rng(0)
    orig = np.asarray(feat_tr[:n_orig], dtype=np.float32)
    olab = np.asarray(y_orig, dtype=np.int64)
    agree = tot = 0
    for m in range(mult):
        base = n_orig * (m + 1)
        probe = rng.choice(n_orig, size=min(n_probe, n_orig), replace=False)
        A_ = np.asarray(feat_tr[base + probe], dtype=np.float32)
        d = (np.sum(A_ * A_, axis=1, keepdims=True)
             + np.sum(orig * orig, axis=1)[None, :]
             - 2.0 * (A_ @ orig.T))
        nn = np.argmin(d, axis=1)
        agree += int(np.sum(olab[nn] == np.asarray(y_aug)[base + probe]))
        tot += len(probe)
    rate = agree / max(tot, 1)
    if rate < 0.90:
        raise AssertionError(
            f"特征行与标签错位：1-NN 类别一致率只有 {rate:.4f}（{agree}/{tot}），"
            f"错位时应 ≈ 0.10 —— 检查 LAYOUT 与 np.tile 是否对应")
    log(f"  对齐自检：1-NN 类别一致率 = {rate:.4f}（{agree}/{tot}）OK")
    return True


# --------------------------------------------------------------------------
# 一次完整实验
# --------------------------------------------------------------------------
def run_one(cfg, run_dir, log, tag=""):
    os.makedirs(run_dir, exist_ok=True)
    tr_x, tr_y, tr_idx, va_idx = load_split(cfg, log)
    x_tr01, y_tr, x_val01, y_val, p0_stats = get_p0(tr_x, tr_y, tr_idx, va_idx, cfg, log)
    log(f"  train {x_tr01.shape}  val {x_val01.shape}")

    t_feat = time.perf_counter()
    feat_tr, y_aug, feat_val, meta = build_features(x_tr01, y_tr, x_val01, y_val, cfg, run_dir, log)
    check_alignment(feat_tr, y_aug, len(y_tr), int(cfg["aug_mult"]), y_tr, log)
    log(f"  特征 {feat_tr.shape} / val {feat_val.shape}，累计 {time.perf_counter() - t_feat:.1f}s")

    # z-score → PCA → L2（只拟合 train）
    key = "pipe_" + cache_key(cfg) + f"_k{cfg['pca_k'] if cfg['pca_on'] else 'none'}"
    f_pipe = os.path.join(CACHE, f"{key}.npz")
    if os.path.exists(f_pipe):
        log(f"  [cache hit] pipeline {key}")
        pipe = P.FeaturePipeline.load(f_pipe)
    else:
        pipe = P.FeaturePipeline(k=cfg["pca_k"], l2=cfg["l2"], pca=cfg["pca_on"]).fit(feat_tr, block=20000)
        pipe.save(f_pipe)
        if cfg["pca_on"]:
            log(f"  pipeline 拟合完成（k={cfg['pca_k']}，"
                f"95% 方差需 k={pipe.pca.k_for_var(0.95)}，"
                f"90% 需 k={pipe.pca.k_for_var(0.90)}）")
        else:
            log("  pipeline 拟合完成（**不做 PCA**，供消融阶梯用）")
    Z_tr = pipe.transform(feat_tr, block=20000)
    Z_val = pipe.transform(feat_val, block=20000)
    del feat_tr

    # 模型
    model = PegasosSVM(n_cls=10, lam=cfg["lam"], epochs=cfg["epochs"], batch=cfg["batch"],
                       seed=cfg["svm_seed"], delta=cfg["delta"], schedule=cfg["schedule"])
    curve = C.CurveLogger(os.path.join(run_dir, "curves.csv"))
    t_tr = time.perf_counter()
    model.fit(Z_tr, y_aug, Z_val, y_val, curve=curve, log=log)
    train_sec = time.perf_counter() - t_tr
    curve.close()

    # 用**最后一个 epoch 的 W** 评估（凸问题、无早停概念；best 仅作对照记录）
    pred = model.predict(Z_val)
    val_acc = float(np.mean(pred == y_val))
    val_err = int(np.sum(pred != y_val))
    train_acc = float(np.mean(model.predict(Z_tr) == y_aug))
    cm = C.confusion_matrix(pred, y_val)
    np.savez(os.path.join(run_dir, "cm.npz"), cm=cm)
    err_idx = np.flatnonzero(pred != y_val)
    np.savez(os.path.join(run_dir, "val_errors.npz"), idx=err_idx,
             pred=pred[err_idx], true=y_val[err_idx])
    np.save(os.path.join(run_dir, "val_pred.npy"), pred)

    # 落盘模型 + 预处理参数（文档 §4.6：这是作业"保存预处理参数"条款的天然加分点）
    mdir = os.path.join(run_dir, "model")
    os.makedirs(mdir, exist_ok=True)
    model.save(os.path.join(mdir, "svm.npz"))
    pipe.save(os.path.join(mdir, "pipeline.npz"))
    meta_out = dict(exp_id=os.path.basename(run_dir), tag=tag, cfg={k: str(v) for k, v in cfg.items()},
                    pca_k=int(cfg["pca_k"]), parts=list(cfg["parts"]),
                    deskew_mode=cfg["deskew_mode"], deskew_clip=str(cfg["deskew_clip"]),
                    seed=int(cfg["seed"]), aug_seed=int(cfg["aug_seed"]), svm_seed=int(cfg["svm_seed"]),
                    n_train_orig=int(len(y_tr)), n_train_aug=int(len(y_aug)), n_val=int(len(y_val)),
                    p0_stats=p0_stats)
    C.dump_json(os.path.join(mdir, "meta.json"), meta_out)

    model_mb = sum(os.path.getsize(os.path.join(mdir, f)) for f in os.listdir(mdir)) / 2 ** 20
    ep_sec = [h["epoch_sec"] for h in model.history]
    res = dict(
        exp_id=os.path.basename(run_dir), tag=tag,
        val_acc=val_acc, val_err_n=val_err, val_loss=float(model.loss(Z_val, y_val)),
        train_acc=train_acc, train_loss=float(model.loss(Z_tr, y_aug)),
        gap=train_acc - val_acc,
        val_viol_rate=float(model.violation_rate(Z_val, y_val)),
        epochs=int(cfg["epochs"]), batch=int(cfg["batch"]), lam=float(cfg["lam"]),
        pca_k=int(cfg["pca_k"]), aug_mult=int(cfg["aug_mult"]), parts=",".join(cfg["parts"]),
        n_train_aug=int(len(y_aug)), n_val=int(len(y_val)),
        params=int(10 * (cfg["pca_k"] if cfg["pca_on"] else Z_tr.shape[1])),
        train_sec=round(train_sec, 1), total_sec=round(time.perf_counter() - t_feat, 1),
        epoch_sec_med=round(float(np.median(ep_sec)), 2) if ep_sec else 0.0,
        peak_mem_mb=round(C.peak_mem_mb(), 1), model_mb=round(model_mb, 3),
        best_epoch=model.best.get("epoch", -1), best_val_acc=model.best.get("val_acc", -1.0),
        p0_stats=p0_stats,
    )
    C.dump_json(os.path.join(run_dir, "run_summary.json"), res)
    C.append_summary(os.path.join(HERE, "summary.csv"), {
        "exp_id": res["exp_id"], "route": "05", "scheme": "A", "variant": tag,
        "level": "L0", "change_point": tag, "seed": cfg["seed"], "split": "48k/12k",
        "n_train": res["n_train_aug"], "n_val": res["n_val"],
        "val_acc": res["val_acc"], "val_err_n": res["val_err_n"], "val_loss": res["val_loss"],
        "best_epoch": res["best_epoch"], "test_acc": "",
        "epochs": res["epochs"], "batch": res["batch"], "lr": "pegasos", "wd": res["lam"],
        "dropout": "", "aug": f"x{res['aug_mult']}", "params": res["params"],
        "train_sec": res["train_sec"], "epoch_sec_med": res["epoch_sec_med"],
        "peak_mem_mb": res["peak_mem_mb"], "model_mb": res["model_mb"], "note": tag,
    })
    # 损失曲线（作业报告硬性要求）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in model.history]
        fig, ax1 = plt.subplots(figsize=(7, 4.5))
        ax1.plot(ep, [h["train_loss"] for h in model.history], "b-", label="train hinge loss")
        ax1.plot(ep, [h["val_loss"] for h in model.history], "b--", label="val hinge loss")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("hinge loss", color="b")
        ax2 = ax1.twinx()
        ax2.plot(ep, [h["train_acc"] for h in model.history], "g-", label="train acc")
        ax2.plot(ep, [h["val_acc"] for h in model.history], "r-", label="val acc")
        ax2.plot(ep, [h["val_viol_rate"] for h in model.history], "m:", label="val violation rate")
        ax2.set_ylabel("accuracy / violation rate")
        ax2.set_ylim(0.0, 1.05)
        fig.legend(loc="lower right")
        ax1.set_title(f"{res['exp_id']}  val_acc={val_acc:.6f} ({val_err} err)")
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "loss_curve.png"), dpi=130)
        plt.close(fig)
    except Exception as ex:                       # 出图失败不影响数值结论
        log(f"  [warn] 损失曲线出图失败：{ex}")

    log(f"  >>> val_acc={val_acc:.6f}  错 {val_err}/{len(y_val)}  train_acc={train_acc:.6f}  "
        f"gap={res['gap']:.4f}  训练 {train_sec:.1f}s  峰值 {res['peak_mem_mb']} MB")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--aug-mult", type=int, default=None)
    ap.add_argument("--pca-k", type=int, default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--no-center", action="store_true")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--no-pca", action="store_true")
    ap.add_argument("--deskew-clip", type=float, default=None,
                    help="去斜限幅（rad）；None = 用文档值 0.35（±20°），0 = 不限幅")
    ap.add_argument("--parts", default=None,
                    help="逗号分隔，可选 hog,proj,zoning,moment,pixel")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    cfg = default_cfg()
    if a.smoke:
        cfg.update(n_train=2000, n_val=1000, epochs=3, aug_mult=1)
    for k, v in [("n_train", a.n_train), ("n_val", a.n_val), ("aug_mult", a.aug_mult),
                 ("pca_k", a.pca_k), ("lam", a.lam), ("epochs", a.epochs), ("batch", a.batch)]:
        if v is not None:
            cfg[k] = v
    if a.no_aug:
        cfg["aug_mult"] = 0
    if a.no_deskew:
        cfg["deskew_on"] = False
    if a.no_center:
        cfg["center_on"] = False
    if a.no_crop:
        cfg["crop_on"] = False
    if a.no_pca:
        cfg["pca_on"] = False
    if a.deskew_clip is not None:
        cfg["deskew_clip"] = None if a.deskew_clip == 0 else a.deskew_clip
    if a.parts:
        cfg["parts"] = a.parts.split(",")

    run_dir = os.path.join(RUNS, a.exp_id)
    os.makedirs(run_dir, exist_ok=True)
    log = C.Logger(os.path.join(run_dir, "log.txt")).log
    log(f"=== {a.exp_id} {a.tag} ===")
    log(f"cfg = {json.dumps({k: str(v) for k, v in cfg.items()}, ensure_ascii=False)}")
    t0 = time.perf_counter()
    res = run_one(cfg, run_dir, log, tag=a.tag)
    log(f"总耗时 {time.perf_counter() - t0:.1f}s")
    print(json.dumps({k: v for k, v in res.items() if k != "p0_stats"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
