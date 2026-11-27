"""路线 05 / 方案 A 的消融实验（文档 §7.6 调参策略第 1 步 + §10.1 特征消融阶梯）。

三种模式：

    python ablate.py --grid            # λ × epochs 网格（文档 §7.6：先固定特征与增强，只调这两个）
    python ablate.py --ladder          # §10.1 特征消融阶梯，把文档的"估计值"换成实测值
    python ablate.py --gap             # 把 train−val gap 拆成"原图部分 / 增强副本部分"

**为什么值得做**：文档 §10.1 的 14 行全是"先验估计区间"，明说"实现时必须用验证集逐项实测并把
真实数字替换进来"。方案 A 端到端只要 ~5 min（特征缓存后单次训练 ~16 s），**这张表真的跑得起** ——
这是它相对路线 03（3.7 h/次）最大的报告价值。

依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import argparse
import json
import os
import sys
import time

import numpy as np

import common as C
import features as F
import pipeline as P
import preprocess as PP
import train as T
from svm import PegasosSVM

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def _log(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return C.Logger(path).log


def prepare(cfg, log):
    """拿到 (Z_tr, y_aug, Z_val, y_val, n_orig)。复用 train.py 的缓存。"""
    tr_x, tr_y, tr_idx, va_idx = T.load_split(cfg, log)
    x_tr01, y_tr, x_val01, y_val, p0_stats = T.get_p0(tr_x, tr_y, tr_idx, va_idx, cfg, log)
    feat_tr, y_aug, feat_val, meta = T.build_features(x_tr01, y_tr, x_val01, y_val, cfg, RUNS, log)
    key = "pipe_" + T.cache_key(cfg) + f"_k{cfg['pca_k'] if cfg['pca_on'] else 'none'}"
    f_pipe = os.path.join(T.CACHE, f"{key}.npz")
    if os.path.exists(f_pipe):
        pipe = P.FeaturePipeline.load(f_pipe)
    else:
        pipe = P.FeaturePipeline(k=cfg["pca_k"], l2=cfg["l2"], pca=cfg["pca_on"]).fit(feat_tr, block=20000)
        pipe.save(f_pipe)
    Z_tr = pipe.transform(feat_tr, block=20000)
    Z_val = pipe.transform(feat_val, block=20000)
    del feat_tr
    return Z_tr, y_aug, Z_val, y_val, len(y_tr), pipe


def fit_eval(Z_tr, y_aug, Z_val, y_val, cfg, log, n_probe=20000):
    model = PegasosSVM(n_cls=10, lam=cfg["lam"], epochs=cfg["epochs"], batch=cfg["batch"],
                       seed=cfg["svm_seed"], delta=cfg["delta"], schedule=cfg["schedule"])
    t0 = time.perf_counter()
    model.fit(Z_tr, y_aug, Z_val, y_val, log=None)
    sec = time.perf_counter() - t0
    pred = model.predict(Z_val)
    va = float(np.mean(pred == y_val))
    # train_acc 只在**原图行**上算（前 n_probe 行可能全是原图，见 gap 模式）
    return dict(val_acc=va, val_err=int(np.sum(pred != y_val)),
                val_loss=float(model.loss(Z_val, y_val)),
                val_viol=float(model.violation_rate(Z_val, y_val)),
                train_acc=float(np.mean(model.predict(Z_tr) == y_aug)),
                train_loss=float(model.loss(Z_tr, y_aug)),
                W_norm=float(np.linalg.norm(model.W)),
                train_sec=round(sec, 1), peak_mem_mb=round(C.peak_mem_mb(), 1),
                best_ep=model.best.get("epoch", -1), best_val_acc=model.best.get("val_acc", -1.0))


def mode_grid(log):
    """文档 §7.6 第 1 步：固定特征与增强，只调 λ × epochs（4×3 = 12 组）。"""
    rows = []
    for lam in (1e-5, 1e-4, 1e-3, 1e-2):
        for ep in (10, 20, 40):
            cfg = T.default_cfg()
            cfg.update(lam=lam, epochs=ep)
            Z_tr, y_aug, Z_val, y_val, n_orig, _ = prepare(cfg, log)
            r = fit_eval(Z_tr, y_aug, Z_val, y_val, cfg, log)
            r.update(lam=lam, epochs=ep, D=Z_tr.shape[1])
            rows.append(r)
            log(f"λ={lam:<8} ep={ep:<3} val_acc={r['val_acc']:.6f} 错={r['val_err']:<5} "
                f"|W|={r['W_norm']:.2f} best@{r['best_ep']} {r['train_sec']}s")
            print(json.dumps(r, ensure_ascii=False))
            del Z_tr
    out = os.path.join(RUNS, "EXP-05-A-04_超参网格.json")
    C.dump_json(out, dict(exp_id="EXP-05-A-04", rows=rows))
    log(f"网格完成 → {out}")
    best = max(rows, key=lambda r: r["val_acc"])
    log(f"最优：λ={best['lam']} epochs={best['epochs']} val_acc={best['val_acc']:.6f} "
        f"（默认 λ=1e-4/20ep 见 L0）")


# §10.1 特征消融阶梯（每一项 = 在上一行基础上加一项）
LADDER = [
    # (行号, 说明, parts, crop, center, deskew, aug_mult, pca_on, pca_k)
    (0, "原始 784 像素 /255，无任何预处理", ["pixel"], False, False, False, 0, False, 0),
    (1, "+ 极性/裁剪/尺寸归一化/质心居中", ["pixel"], True, True, False, 0, False, 0),
    (2, "+ deskew 去斜", ["pixel"], True, True, True, 0, False, 0),
    (3, "+ 仿射增强 ×4", ["pixel"], True, True, True, 4, False, 0),
    (4, "换 HOG(324) 替代 784 像素", ["hog"], True, True, True, 4, False, 0),
    (5, "+ 投影直方图 (112)", ["hog", "proj"], True, True, True, 4, False, 0),
    (6, "+ zoning (69)", ["hog", "proj", "zoning"], True, True, True, 4, False, 0),
    (7, "+ 全局矩 (10)", ["hog", "proj", "zoning", "moment"], True, True, True, 4, False, 0),
    (8, "+ PCA-200（去噪/去相关）", ["hog", "proj", "zoning", "moment"], True, True, True, 4, True, 200),
]


def mode_ladder(log, lam=None, epochs=None):
    rows = []
    for (i, desc, parts, crop, center, deskew, mult, pca_on, pca_k) in LADDER:
        cfg = T.default_cfg()
        cfg.update(parts=parts, crop_on=crop, center_on=center, deskew_on=deskew,
                   aug_mult=mult, pca_on=pca_on, pca_k=(pca_k if pca_k else 200))
        if lam is not None:
            cfg["lam"] = lam
        if epochs is not None:
            cfg["epochs"] = epochs
        t0 = time.perf_counter()
        Z_tr, y_aug, Z_val, y_val, n_orig, _ = prepare(cfg, log)
        r = fit_eval(Z_tr, y_aug, Z_val, y_val, cfg, log)
        r.update(row=i, desc=desc, parts=",".join(parts), D=int(Z_tr.shape[1]),
                 aug_mult=mult, pca=("200" if pca_on else "off"),
                 n_train=int(len(y_aug)), lam=cfg["lam"], epochs=cfg["epochs"],
                 total_sec=round(time.perf_counter() - t0, 1))
        rows.append(r)
        log(f"[{i}] {desc[:34]:<34} D={r['D']:<4} aug×{mult} pca={r['pca']:<4} "
            f"val_acc={r['val_acc']:.6f} 错={r['val_err']:<5} train_acc={r['train_acc']:.6f} "
            f"gap={r['train_acc'] - r['val_acc']:+.4f}")
        print(json.dumps(r, ensure_ascii=False))
        del Z_tr
    out = os.path.join(RUNS, "EXP-05-A-05_特征消融阶梯.json")
    C.dump_json(out, dict(exp_id="EXP-05-A-05", rows=rows))
    log(f"阶梯完成 → {out}")
    print("\n=== §10.1 实测 vs 文档估计 ===")
    print(f"{'行':<3}{'配置':<36}{'实测 val_acc':>13}{'文档估计':>10}")
    doc_est = ["88.0", "89.5", "91.5", "92.4", "97.6", "98.1", "98.3", "98.4", "98.6"]
    for r in rows:
        print(f"{r['row']:<3}{r['desc'][:34]:<36}{r['val_acc'] * 100:>12.3f}%{doc_est[r['row']]:>10}%")


def mode_gap(log):
    """把 train−val gap 拆开：原图部分 vs 增强副本部分。

    §4.13 的"gap 符号判失败模式"在**训练集含增强副本**时会给出**符号反转**：
    增加的 4/5 是人为加难的扰动副本，train_acc 天然被拉低。
    ⇒ 判据必须剥掉增强再看，否则会把"正常"误诊为"欠拟合"。
    """
    cfg = T.default_cfg()
    tr_x, tr_y, tr_idx, va_idx = T.load_split(cfg, log)
    x_tr01, y_tr, x_val01, y_val, _ = T.get_p0(tr_x, tr_y, tr_idx, va_idx, cfg, log)
    feat_tr, y_aug, feat_val, meta = T.build_features(x_tr01, y_tr, x_val01, y_val, cfg, RUNS, log)
    key = "pipe_" + T.cache_key(cfg) + f"_k{cfg['pca_k']}"
    f_pipe = os.path.join(T.CACHE, f"{key}.npz")
    pipe = P.FeaturePipeline.load(f_pipe) if os.path.exists(f_pipe) else None
    if pipe is None:
        pipe = P.FeaturePipeline(k=cfg["pca_k"]).fit(feat_tr)
        pipe.save(f_pipe)
    Z_tr = pipe.transform(feat_tr, block=20000)
    Z_val = pipe.transform(feat_val, block=20000)
    n = len(y_tr)
    model = PegasosSVM(lam=cfg["lam"], epochs=cfg["epochs"], batch=cfg["batch"], seed=cfg["svm_seed"])
    model.fit(Z_tr, y_aug, Z_val, y_val, log=None)
    pred_tr = model.predict(Z_tr)
    acc_all = float(np.mean(pred_tr == y_aug))
    acc_orig = float(np.mean(pred_tr[:n] == y_aug[:n]))
    acc_aug = float(np.mean(pred_tr[n:] == y_aug[n:]))
    val_acc = float(np.mean(model.predict(Z_val) == y_val))
    print(f"train_acc(全部 240k)  = {acc_all:.6f}")
    print(f"train_acc(原图 48k)   = {acc_orig:.6f}   ← 剥掉增强后的真实拟合度")
    print(f"train_acc(增强 192k)  = {acc_aug:.6f}   ← 扰动副本，天然更难")
    print(f"val_acc(12k, 干净)    = {val_acc:.6f}")
    print(f"gap(全部)             = {acc_all - val_acc:+.4f}")
    print(f"gap(原图, 剥掉增强)   = {acc_orig - val_acc:+.4f}   ← 判失败模式要看这个")
    C.dump_json(os.path.join(RUNS, "EXP-05-A-03_gap分解.json"),
                dict(train_acc_all=acc_all, train_acc_orig=acc_orig, train_acc_aug=acc_aug,
                     val_acc=val_acc, gap_all=acc_all - val_acc, gap_orig=acc_orig - val_acc))
    log(f"gap 分解：全部 {acc_all - val_acc:+.4f} / 原图 {acc_orig - val_acc:+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--gap", action="store_true")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    log = _log(os.path.join(RUNS, "ablate_log.txt"))
    if a.grid:
        mode_grid(log)
    if a.ladder:
        mode_ladder(log, lam=a.lam, epochs=a.epochs)
    if a.gap:
        mode_gap(log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
