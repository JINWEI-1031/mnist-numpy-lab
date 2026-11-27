"""方案 C「线性 SVM（多类 hinge + Pegasos）」—— 训练与验证脚本。

用法（默认即 01 文档 §6.5 的默认行，L0 原样）：
    python train.py
        # 48k/12k（与方案 A/B 同一划分），×2 平移增强，逐像素标准化（§6.4 必须做）
        # λ=1e-4 / 次梯度 SGD lr1e-3 / bs256 / 60 epoch + 早停 patience5
        # Weston–Watkins hinge（Δ=1.0）+ 球投影 on（Frobenius 范数）
    python train.py --smoke              # 冒烟：6k/2k，8 epoch
    python train.py --lam 1e-3            # L1 单变量：只改 λ
    python train.py --update pegasos      # L1：改更新规则（η_t = 1/(λt)）
    python train.py --loss cs             # L1：改 hinge 形式（Crammer–Singer）

产出：
    model/svm.npz, model/std.npz, model/config.json
    curves.npz（每 epoch 的 train/val hinge loss 与 acc）+ loss_curve.png
    results.csv（01 文档 §2.2 口径追加一行）, log.txt, val_errors.npz, split_idx.npz
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C
from preprocess import Preprocessor, Standardizer, make_augmented, polarity_fix
from svm import LinearSVM, grad_check

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
A_SPLIT = os.path.join(PARENT, "方案A_增强kNN", "split_idx.npz")
B_SPLIT = os.path.join(PARENT, "方案B_Softmax", "split_idx.npz")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default=HERE)
    p.add_argument("--smoke", action="store_true", help="小样本冒烟")
    p.add_argument("--n_train", type=int, default=0, help="0=用全部分层划分结果")
    p.add_argument("--n_val", type=int, default=0)
    # ---- 超参（默认 = 01 文档 §6.5 默认行） ----
    p.add_argument("--lam", type=float, default=1e-4, help="L2 正则 λ（§6.5 默认 1e-4）")
    p.add_argument("--lr", type=float, default=1e-3, help="固定 lr（update=sgd 时生效）")
    p.add_argument("--update", default="sgd", choices=["sgd", "pegasos"])
    p.add_argument("--proj", default="fro", choices=["fro", "col", "off"],
                   help="球投影：fro=按 ‖W‖_F / col=按每类列范数 / off=不做")
    p.add_argument("--loss", default="ww", choices=["ww", "cs"],
                   help="hinge 形式：ww=Weston–Watkins（默认）/ cs=Crammer–Singer")
    p.add_argument("--delta", type=float, default=1.0, help="间隔 Δ，§6.2(a) 固定 1.0")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=5)
    # ---- 预处理 / 增强（§6.4 与方案 B 一致；标准化在本方案必须做） ----
    p.add_argument("--aug", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--shift_range", type=int, default=2,
                   help="平移增强的位移幅度（整数像素，采样 U{-r..r}²）")
    p.add_argument("--std_mode", default="per_pixel", choices=["per_pixel", "global", "none"])
    p.add_argument("--sigma_floor", type=float, default=0.1, help="σ 下界 clamp（文档 §5.4）")
    p.add_argument("--std_fit", default="aug", choices=["aug", "clean"],
                   help="mu/sigma 拟合在增强后的 TRAIN 还是干净 TRAIN 上")
    p.add_argument("--seed", type=int, default=C.SEED)
    # ---- 其它 ----
    p.add_argument("--grad_check", type=int, default=1)
    p.add_argument("--plot", type=int, default=1)
    p.add_argument("--save_model", type=int, default=1)
    p.add_argument("--tag", default="", help="写入 results.csv 的 note")
    p.add_argument("--variant", default="C")
    return p


def main():
    args = build_parser().parse_args()
    if args.smoke:
        args.n_train = args.n_train or 6000
        args.n_val = args.n_val or 2000
        args.epochs = 8
        args.save_model = 0
        args.plot = 0
        args.variant = "C-smoke"

    out = args.outdir
    os.makedirs(out, exist_ok=True)
    log = C.Logger(os.path.join(out, "log.txt"))
    log.log(f"=== 方案C 启动 === args={vars(args)}")
    T = C.Timer()

    # ---------------------------------------------------------------- 数据
    tr_x, tr_y, _te_x, _te_y = C.load_mnist()
    split_path = os.path.join(out, "split_idx.npz")
    if os.path.exists(split_path):
        tr_idx, va_idx = C.load_split(split_path)
        log.log(f"复用已落盘划分 {split_path}")
    else:
        tr_idx, va_idx = C.stratified_split(tr_y, val_frac=0.2, seed=args.seed)
        C.save_split(split_path, tr_idx, va_idx, seed=args.seed)
        log.log(f"新划分落盘 {split_path}")
    # 与方案 A / B 用同一划分（文档 §2.1 四方案共用）—— 交叉校验
    for tag, path in (("A", A_SPLIT), ("B", B_SPLIT)):
        if os.path.exists(path):
            o_tr, o_va = C.load_split(path)
            same = (len(o_tr) == len(tr_idx) and np.array_equal(o_tr, tr_idx)
                    and np.array_equal(o_va, va_idx))
            log.log(f"[自检] 与方案{tag}划分{'一致 ✅' if same else '不一致 ❌'}"
                    f"（{tag}: {len(o_tr)}/{len(o_va)}）")
            assert same, f"方案 C 与方案 {tag} 的划分不一致，方案间不可比！"

    if args.n_train:
        tr_idx = C.subsample_stratified(tr_idx, tr_y, args.n_train, seed=args.seed)
    if args.n_val:
        va_idx = C.subsample_stratified(va_idx, tr_y, args.n_val, seed=args.seed)
    Xtr_raw = np.ascontiguousarray(tr_x[tr_idx])          # (n,28,28) uint8
    ytr = tr_y[tr_idx]
    Xva_raw = np.ascontiguousarray(tr_x[va_idx])
    yva = tr_y[va_idx]
    log.log(f"TRAIN={len(tr_idx)} VAL={len(va_idx)}  加载+划分 {T.lap('load'):.1f}s")

    # -------------------------------------------------- 极性校正 + ×N 平移增强
    Xtr_u8 = polarity_fix(Xtr_raw)                        # (n,28,28) uint8
    cache = os.path.join(out, f"aug_u8_a{args.aug}r{args.shift_range}_s{args.seed}.npy")
    if args.smoke or args.n_train:
        aug_imgs = make_augmented(Xtr_u8, args.aug, np.random.default_rng(args.seed),
                                  shift_range=args.shift_range)
    elif os.path.exists(cache):
        aug_imgs = np.load(cache)
        log.log(f"复用增强缓存 {cache} shape={aug_imgs.shape}")
    else:
        aug_imgs = make_augmented(Xtr_u8, args.aug, np.random.default_rng(args.seed),
                                  shift_range=args.shift_range)
        np.save(cache, aug_imgs)
        log.log(f"增强缓存落盘 {cache} shape={aug_imgs.shape} "
                f"({aug_imgs.nbytes / 1024 / 1024:.0f} MB)")
    Xtr_aug_u8 = aug_imgs.reshape(len(aug_imgs), 784)     # uint8，按 batch 才转 float32
    ytr_aug = np.tile(ytr, args.aug)
    assert Xtr_aug_u8.shape[0] == len(ytr_aug)
    log.log(f"增强完成 ×{args.aug}（位移 ±{args.shift_range}px）→ {Xtr_aug_u8.shape[0]} 样本  "
            f"{T.lap('augment'):.1f}s  峰值内存 {C.mem_mb():.0f}MB")

    # ------------------------------------------------------------ 标准化统计量
    std = Standardizer(mode=args.std_mode, sigma_floor=args.sigma_floor)
    fit_src = Xtr_aug_u8 if args.std_fit == "aug" else Xtr_u8.reshape(len(Xtr_u8), 784)
    std.fit_u8(fit_src)
    log.log(f"标准化 fit（{args.std_mode}，n={fit_src.shape[0]}，σ_floor={args.sigma_floor}）"
            f"  mu[0:3]={np.atleast_1d(std.mu)[:3]} sigma[0:3]={np.atleast_1d(std.sigma)[:3]}  "
            f"{T.lap('std_fit'):.1f}s")

    prep = Preprocessor(std)
    Xva = prep.transform(Xva_raw)
    log.log(f"VAL 预处理完成 {Xva.shape}  {T.lap('prep_val'):.1f}s")

    # ------------------------------------------------------------ 梯度检查
    gc = None
    if args.grad_check:
        idx_gc = np.random.default_rng(args.seed).choice(Xtr_aug_u8.shape[0], 256, replace=False)
        gc = grad_check(LinearSVM(784, 10, lam=args.lam, seed=args.seed),
                        prep.transform_u8_flat(Xtr_aug_u8[idx_gc]), ytr_aug[idx_gc],
                        seed=args.seed, loss_form=args.loss, delta=args.delta)
        log.log(f"[梯度检查] loss={args.loss} n={gc['n_sample']} probe_W={gc['n_probe_W']} "
                f"probe_b={gc['n_probe_b']} eps={gc['eps']} safe={gc['safe']} → "
                f"max_rel_W={gc['max_rel_W']:.3e} mean_rel_W={gc['mean_rel_W']:.3e} "
                f"max_rel_b={gc['max_rel_b']:.3e} → {'PASS ✅' if gc['passed'] else 'FAIL ❌'}")
        assert gc["passed"], "梯度检查未通过（解析次梯度与数值梯度不一致）"
        T.lap("grad_check")

    # ------------------------------------------------------------ 训练
    model = LinearSVM(784, 10, lam=args.lam, seed=args.seed)
    t0 = time.perf_counter()
    hist = model.fit(Xtr_aug_u8, ytr_aug, prep, Xva, yva,
                     lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                     patience=args.patience, update=args.update, proj=args.proj,
                     loss_form=args.loss, delta=args.delta, seed=args.seed, log=log.log)
    fit_sec = time.perf_counter() - t0
    n_ep = len(hist["epoch"])
    log.log(f"训练完成：{n_ep} epoch，最佳 epoch={hist['best_epoch']}，总耗时 {fit_sec:.1f}s，"
            f"单 epoch 均值 {fit_sec / max(n_ep, 1):.1f}s，‖W‖={float(np.sqrt(np.sum(model.W ** 2))):.2f}"
            f"（球上限 1/√λ={1 / np.sqrt(args.lam):.1f}），投影生效步数={hist['n_proj_active']}")

    # ------------------------------------------------------------ 最终评估
    t0 = time.perf_counter()
    pred = model.predict(Xva)
    pred_sec = time.perf_counter() - t0
    acc = C.accuracy(pred, yva)
    n_err = int(len(yva) - np.count_nonzero(pred == yva))
    cm = C.confusion_matrix(pred, yva)
    cls_acc = C.per_class_acc(cm)
    log.log(f"最终 val_acc={acc:.4f}（{n_err} 错 / {len(yva)}） 推理 {pred_sec:.2f}s")
    for (i, j), cnt in C.top_confusions(cm, top=8):
        log.log(f"  混淆 {i}->{j}: {cnt}")
    log.log("  各类准确率: " + " ".join(f"{d}:{a:.3f}" for d, a in enumerate(cls_acc)))

    err_mask = pred != yva
    np.savez(os.path.join(out, "val_errors.npz"),
             val_idx=va_idx[err_mask], true=yva[err_mask], pred=pred[err_mask])
    log.log(f"错例索引已落盘 val_errors.npz（{int(err_mask.sum())} 条）")

    # ------------------------------------------------------------ 曲线与模型
    np.savez(os.path.join(out, "curves.npz"),
             epoch=np.array(hist["epoch"]), train_loss=np.array(hist["train_loss"]),
             val_loss=np.array(hist["val_loss"]), train_acc=np.array(hist["train_acc"]),
             val_acc=np.array(hist["val_acc"]), epoch_sec=np.array(hist["epoch_sec"]),
             w_norm=np.array(hist["w_norm"]))
    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ep = hist["epoch"]
            lbl = "Weston–Watkins" if args.loss == "ww" else "Crammer–Singer"
            ax[0].plot(ep, hist["train_loss"], label=f"train (hinge {lbl}+L2)")
            ax[0].plot(ep, hist["val_loss"], label=f"val (hinge {lbl}+L2)")
            ax[0].axvline(hist["best_epoch"], color="gray", ls="--", lw=1,
                          label=f"best epoch {hist['best_epoch']}")
            ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
            ax[0].set_title("线性 SVM 损失曲线（§2.4 曲线①）")
            ax[1].plot(ep, hist["train_acc"], label="train acc")
            ax[1].plot(ep, hist["val_acc"], label="val acc")
            ax[1].axvline(hist["best_epoch"], color="gray", ls="--", lw=1)
            ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend()
            ax[1].set_title("train / val 准确率")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "loss_curve.png"), dpi=120)
            plt.close(fig)
            log.log("损失曲线已输出 loss_curve.png")
        except Exception as e:                                    # 绘图失败不影响主流程
            log.log(f"[警告] 绘图失败：{e}")

    if args.save_model:
        mdir = os.path.join(out, "model")
        os.makedirs(mdir, exist_ok=True)
        model.save(os.path.join(mdir, "svm.npz"))
        std.save(os.path.join(mdir, "std.npz"))
        C.dump_json(os.path.join(mdir, "config.json"), dict(
            env=dict(python=sys.version.split()[0], numpy=np.__version__,
                     platform=sys.platform),
            algo="linear_svm_multiclass_hinge", variant=args.variant,
            n_features=784, n_classes=10, lam=args.lam, update=args.update,
            proj=args.proj, loss_form=args.loss, delta=args.delta,
            lr=(args.lr if args.update == "sgd" else "pegasos 1/(lam*t)"),
            batch_size=args.batch_size, epochs_config=args.epochs,
            epochs_ran=n_ep, best_epoch=int(hist["best_epoch"]), patience=args.patience,
            aug_factor=args.aug,
            aug_shifts=("none（不做增强）" if args.aug == 1
                        else f"uniform int in [-{args.shift_range},{args.shift_range}]^2"),
            std_fit_on=args.std_fit, seed=args.seed,
            val_acc=acc, n_val=len(yva), best_val_acc=float(max(hist["val_acc"])),
            grad_check={k: gc[k] for k in
                        ("n_sample", "n_probe_W", "n_probe_b", "eps", "safe", "loss_form",
                         "max_rel_W", "mean_rel_W", "max_rel_b", "mean_rel_b",
                         "passed")} if gc else None,
            **prep.config(),
        ))
        size = sum(os.path.getsize(os.path.join(mdir, f)) for f in os.listdir(mdir))
        log.log(f"model/ 已保存，体积 {size / 1024:.0f} KB")

    C.append_result(os.path.join(out, "results.csv"), dict(
        algo="linear_svm", variant=args.variant,
        key_hparams=f"{args.update};proj={args.proj};loss={args.loss};lr{args.lr};"
                    f"bs{args.batch_size};lam={args.lam};{n_ep}ep;"
                    f"augx{args.aug}r{args.shift_range};std={args.std_mode}",
        val_acc=f"{acc:.4f}", val_err=f"{1 - acc:.4f}", n_val=len(yva),
        fit_sec=f"{fit_sec:.1f}", predict_val_sec=f"{pred_sec:.2f}",
        predict_10k_sec="", peak_mem_mb=f"{C.peak_mem_mb():.0f}",
        n_proto=Xtr_aug_u8.shape[0], note=args.tag,
    ))

    log.log(f"总耗时 {sum(t for _, t in T.marks) + fit_sec:.1f}s  "
            f"峰值内存 {C.peak_mem_mb():.0f}MB")
    log.close()


if __name__ == "__main__":
    main()
