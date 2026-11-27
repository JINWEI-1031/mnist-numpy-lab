"""方案 A「Deskew-PCA64-AffineProto」增强 kNN —— 训练（= 构造原型集）与验证脚本。

用法（默认即 01 文档 §10.1 的推荐配置，L0 原样）：
    python train.py                       # 全量 48k/12k，×9 增强，k=5
    python train.py --smoke                # 冒烟：3k/1k，×5 增强
    python train.py --sweep_k 1,3,5,7,9,15 # 原型集只建一次，扫 k

产出：
    model/knn_protos.npz, model/pca.npz, model/config.json
    results.csv（01 文档 §2.2 口径追加一行）, log.txt, split_idx.npz
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from augment import get_shifts, shift_view
from knn import KNNClassifier
from preprocess import PCA, Preprocessor

HERE = os.path.dirname(os.path.abspath(__file__))


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default=HERE)
    p.add_argument("--smoke", action="store_true", help="小样本冒烟")
    p.add_argument("--n_train", type=int, default=0, help="0=用全部分层划分结果")
    p.add_argument("--n_val", type=int, default=0)
    # ---- 超参（默认 = 01 文档 §4.7 / §10.1） ----
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--weights", default="linear", choices=["uniform", "linear", "inverse"])
    p.add_argument("--pca_dim", type=int, default=64)
    p.add_argument("--aug", type=int, default=9, choices=[1, 5, 9, 13])
    p.add_argument("--deskew", type=int, default=1)
    p.add_argument("--center", type=int, default=1)
    p.add_argument("--deskew_mode", default="vertical", choices=["vertical", "horizontal"])
    p.add_argument("--alpha_clip", type=float, default=0.5, help="去斜剪切因子限幅（文档 §4.7 默认 0.5）")
    p.add_argument("--pca_fit", default="aug", choices=["aug", "clean"])
    p.add_argument("--blur", type=int, default=0)
    p.add_argument("--seed", type=int, default=C.SEED)
    # ---- 其它 ----
    p.add_argument("--sweep_k", default="", help="逗号分隔的 k 列表，原型集只建一次")
    p.add_argument("--save_model", type=int, default=1)
    p.add_argument("--tag", default="", help="写入 results.csv 的 note")
    p.add_argument("--variant", default="A++")
    return p


def main():
    args = build_parser().parse_args()
    if args.smoke:
        args.n_train = args.n_train or 3000
        args.n_val = args.n_val or 1000
        args.aug = 5
        args.save_model = 0
        args.variant = "A++-smoke"

    out = args.outdir
    os.makedirs(out, exist_ok=True)
    log = C.Logger(os.path.join(out, "log.txt"))
    log.log(f"=== 方案A 启动 === args={vars(args)}")

    T = C.Timer()

    # ---------------------------------------------------------------- 数据
    tr_x, tr_y, te_x, te_y = C.load_mnist()
    split_path = os.path.join(out, "split_idx.npz")
    if os.path.exists(split_path):
        tr_idx, va_idx = C.load_split(split_path)
        log.log(f"复用已落盘划分 {split_path}")
    else:
        tr_idx, va_idx = C.stratified_split(tr_y, val_frac=0.2, seed=args.seed)
        C.save_split(split_path, tr_idx, va_idx, seed=args.seed)
        log.log(f"新划分落盘 {split_path}")
    if args.n_train:
        tr_idx = C.subsample_stratified(tr_idx, tr_y, args.n_train, seed=args.seed)
    if args.n_val:
        va_idx = C.subsample_stratified(va_idx, tr_y, args.n_val, seed=args.seed)
    log.log(f"TRAIN={len(tr_idx)} VAL={len(va_idx)}  加载+划分 {T.lap('load'):.1f}s")

    Xtr_raw = np.ascontiguousarray(tr_x[tr_idx])       # (n,28,28) uint8
    ytr = tr_y[tr_idx]
    Xva_raw = np.ascontiguousarray(tr_x[va_idx])
    yva = tr_y[va_idx]

    # ------------------------------------------------------------ 预处理
    prep = Preprocessor(deskew_on=bool(args.deskew), center_on=bool(args.center),
                        blur_on=bool(args.blur), deskew_mode=args.deskew_mode,
                        alpha_clip=args.alpha_clip)
    Xtr_clean = prep.transform(Xtr_raw)                # (n,28,28) float32
    log.log(f"TRAIN 预处理完成 {T.lap('prep_train')}s  峰值内存 {C.mem_mb():.0f}MB")
    Xva_clean = prep.transform(Xva_raw)
    Xva_flat = Xva_clean.reshape(len(va_idx), 784)
    log.log(f"VAL 预处理完成 {T.lap('prep_val')}s")

    shifts = get_shifts(args.aug)
    n_base = len(tr_idx)

    def make_iter(use_clean_only=False):
        src = Xtr_clean
        sh = [(0, 0)] if use_clean_only else shifts

        def gen():
            for (dr, dc) in sh:
                xs = src if (dr == 0 and dc == 0) else shift_view(src, dr, dc)
                xf = xs.reshape(n_base, 784)
                for s in range(0, n_base, 12000):
                    yield xf[s:s + 12000]
        return gen

    fit_on_clean = (args.pca_fit == "clean")
    n_fit = n_base * (1 if fit_on_clean else len(shifts))
    pca = PCA(k=args.pca_dim)
    pca.fit_two_pass(make_iter(use_clean_only=fit_on_clean), n_total=n_fit)
    log.log(f"PCA fit（{'clean' if fit_on_clean else 'aug'} 上，n={n_fit}）完成 "
            f"{T.lap('pca_fit')}s  解释方差比={pca.explained_var_ratio():.4f}")

    # ------------------------------------------------- 构造原型集 + PCA 变换
    n_proto = n_base * len(shifts)
    X_proto = np.empty((n_proto, args.pca_dim), dtype=np.float32)
    y_proto = np.empty(n_proto, dtype=np.int8)
    pos = 0
    for (dr, dc) in shifts:
        xs = Xtr_clean if (dr == 0 and dc == 0) else shift_view(Xtr_clean, dr, dc)
        xf = xs.reshape(n_base, 784)
        start = pos
        for s in range(0, n_base, 12000):
            z = pca.transform(xf[s:s + 12000])
            X_proto[pos:pos + z.shape[0]] = z
            pos += z.shape[0]                      # 写指针必须随分块推进（否则覆盖同一段）
        y_proto[start:pos] = ytr.astype(np.int8)
    assert pos == n_proto, f"写入 {pos} != 预期 {n_proto}"
    # 自检：np.empty 未初始化会留下 NaN/Inf，距离一旦污染就是随机预测（曾在此踩坑）
    assert np.isfinite(X_proto).all(), "X_proto 含 NaN/Inf"
    assert X_proto[:n_base].shape[0] == n_base
    fit_sec = T.lap("build_proto")
    log.log(f"原型集构造完成 N_p={n_proto} {fit_sec:.1f}s  峰值内存 {C.mem_mb():.0f}MB")

    Xva_z = pca.transform(Xva_flat)
    log.log(f"VAL 变换完成 {T.lap('val_transform')}s")

    # ---- 自检：TRAIN 子集自检索准确率（原型集含其自身副本，应接近 100%） ----
    chk_n = min(1000, n_base)
    Xchk_z = X_proto[:chk_n]                       # 第 1 个 shift 是 (0,0) 原图
    clf0 = KNNClassifier(k=args.k, weights=args.weights).fit(X_proto, y_proto)
    pred_chk = clf0.predict(Xchk_z)
    acc_chk = C.accuracy(pred_chk, y_proto[:chk_n].astype(np.int64))
    log.log(f"[自检] TRAIN 前 {chk_n} 个原型的自检索 acc={acc_chk:.4f}（应≈1.0，"
            f"显著偏低说明原型/标签错位）")

    # ---- 预处理一致性自检：同一批图两次 transform 必须逐位相同（§12-2 / R1） ----
    chk = prep.transform(Xva_raw[:64])
    assert np.array_equal(chk, Xva_clean[:64]), "Preprocessor 非确定性！"

    # ------------------------------------------------------------ 评估
    k_list = [int(s) for s in args.sweep_k.split(",") if s.strip()] or [args.k]
    rows = []
    best = None
    for k in k_list:
        clf = KNNClassifier(k=k, weights=args.weights).fit(X_proto, y_proto)
        t0 = time.perf_counter()
        pred = clf.predict(Xva_z)
        pred_sec = time.perf_counter() - t0
        acc = C.accuracy(pred, yva)
        n_err = int(len(yva) - np.count_nonzero(pred == yva))
        cm = C.confusion_matrix(pred, yva)
        log.log(f"k={k} weights={args.weights} -> val_acc={acc:.4f} "
                f"({n_err} 错 / {len(yva)})  推理 {pred_sec:.1f}s")
        rows.append(dict(
            algo="knn", variant=args.variant,
            key_hparams=f"k={k};w={args.weights};pca{args.pca_dim};augx{args.aug};"
                        f"deskew={bool(args.deskew)};center={bool(args.center)};"
                        f"dmode={args.deskew_mode};clip={args.alpha_clip};pca_fit={args.pca_fit}",
            val_acc=f"{acc:.4f}", val_err=f"{1 - acc:.4f}", n_val=len(yva),
            fit_sec=f"{fit_sec:.1f}", predict_val_sec=f"{pred_sec:.1f}",
            predict_10k_sec="", peak_mem_mb=f"{C.peak_mem_mb():.0f}",
            n_proto=n_proto, note=args.tag,
        ))
        if best is None or acc > best[0]:
            best = (acc, k, cm, pred, clf)
    acc, best_k, cm, pred, clf = best

    for r in rows:
        C.append_result(os.path.join(out, "results.csv"), r)

    # ------------------------------------------------------------ 错误分析
    log.log(f"最佳 k={best_k}  val_acc={acc:.4f}  "
            f"错误数={int(len(yva) - np.count_nonzero(pred == yva))}")
    for (i, j), cnt in C.top_confusions(cm, top=8):
        log.log(f"  混淆 {i}->{j}: {cnt}")
    cls_acc = C.per_class_acc(cm)
    log.log("  各类准确率: " + " ".join(f"{d}:{a:.3f}" for d, a in enumerate(cls_acc)))
    soft = clf.soft_risk(Xva_z[:2000], yva[:2000])
    log.log(f"  软化经验风险 R̂(VAL前2000)={soft:.4f}")

    # ------------------------------------------------- 错例落盘（错误分析采集点）
    err_mask = pred != yva
    np.savez(os.path.join(out, "val_errors.npz"),
             val_idx=va_idx[err_mask], true=yva[err_mask], pred=pred[err_mask])
    log.log(f"错例索引已落盘 val_errors.npz（{int(err_mask.sum())} 条）")

    # ------------------------------------------------------------ 保存
    if args.save_model:
        mdir = os.path.join(out, "model")
        os.makedirs(mdir, exist_ok=True)
        best_clf = KNNClassifier(k=best_k, weights=args.weights).fit(X_proto, y_proto)
        best_clf.save(os.path.join(mdir, "knn_protos.npz"))
        pca.save(os.path.join(mdir, "pca.npz"))
        C.dump_json(os.path.join(mdir, "config.json"), dict(
            env=dict(python=sys.version.split()[0], numpy=np.__version__,
                     platform=sys.platform),
            algo="knn", variant=args.variant, k=best_k, weights=args.weights,
            metric="sqeuclidean", pca_dim=args.pca_dim, aug_factor=args.aug,
            shift_set=[list(s) for s in shifts], n_proto=int(n_proto),
            pca_fit_on=args.pca_fit, seed=args.seed,
            val_acc=acc, n_val=len(yva),
            tie_break="smallest_label", proto_order="original_index_ascending",
            **prep.config(),
        ))
        size = sum(os.path.getsize(os.path.join(mdir, f)) for f in os.listdir(mdir))
        log.log(f"model/ 已保存，体积 {size / 1024 / 1024:.1f} MB")

    log.log(f"总耗时 {sum(t for _, t in T.marks):.1f}s  峰值内存 {C.peak_mem_mb():.0f}MB")
    log.close()


if __name__ == "__main__":
    main()
