"""路线 02 / 方案 B「Shallow-Plain」训练脚本 —— 02 文档 §4 全套默认值（L0 落地，禁止夹带私改）。

方案来源：`refs/expert_reports/02_mlp_solutions.md`
    §4.1 结构表 / §4.2 反向传播与优化器超参 / §4.3 预处理 / §4.6 超参表与早停 / §2.5 余弦调度 / §2.10 可复现

**与文档的唯一偏离（已由用户 2026-10-06 拍板，非夹带私改）：**
    文档 §4.6 写 `seed=20261005` + 55k/5k 划分；本实现改用 **seed=20241005 + 48k/12k**（val_frac=0.2），
    与路线 01 三方案完全同口径，保证跨路线 val_acc 可直接横向比较（作业"同一评估数据集"要求，
    且项目规范要求五路线横向对比）。代码内用 assert 与路线 01 落盘的 split_idx.npz 逐位比对来锁死这一点。

L0 默认超参（文档原值）：dims=[784,512,256,10]、Adam η0=1e-3 余弦→1e-5、L2 λ=1e-4、
keep_p=(0.90,0.90)、B=128、E=50、早停 patience=8（上限 70）、He 初始化、无增强、无 BN。

用法：
    python train.py --smoke          # 冒烟：小样本 2 epoch，跑通全链路
    python train.py                  # 全量 L0
    python train.py --lr 2e-3        # L1 单变量调参（一次只改一个）
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from mlp import (cosine_lr, evaluate, forward, grad_global_norm,  # noqa: E402
                 init_opt_state, init_params, optimizer_step,
                 predict_batch, softmax_cross_entropy, backward)
from preprocess import Preprocessor, Standardizer  # noqa: E402

# 路线 01 落盘的划分索引（跨路线同口径的锚点）
REF_SPLIT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "experiments", "01_classical_ml", "方案B_Softmax", "split_idx.npz")

SEED = 20241005          # 见文件头：与路线 01 同口径
SPLIT_HASH_REF = None    # 运行时从 REF_SPLIT 读取


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def build_split(tr_y, val_frac=0.2, seed=SEED):
    """48k/12k 分层划分，并与路线 01 的 split_idx.npz 逐位比对（跨路线可比的硬保证）。"""
    tr_idx, va_idx = common.stratified_split(tr_y, val_frac=val_frac, seed=seed)
    common.save_split(os.path.join(HERE, "split_idx.npz"), tr_idx, va_idx, seed=seed)
    if os.path.exists(REF_SPLIT):
        z = np.load(REF_SPLIT, allow_pickle=False)
        assert np.array_equal(tr_idx, z["train_idx"]), "TRAIN 划分与路线 01 不一致！跨路线比较会失真"
        assert np.array_equal(va_idx, z["val_idx"]), "VAL 划分与路线 01 不一致！跨路线比较会失真"
        print(f"[split] 与路线 01 split_idx.npz 逐位一致 ✅  train={len(tr_idx)} val={len(va_idx)}")
    else:
        print(f"[split] ⚠️ 未找到路线 01 锚点 {REF_SPLIT}，无法校验跨路线一致性")
    return tr_idx, va_idx


# --------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------
def train(args):
    logger = common.Logger(os.path.join(HERE, "log.txt"))
    timer = common.Timer()

    tr_x, tr_y, te_x, te_y = common.load_mnist()
    logger.log(f"数据加载完成 tr={tr_x.shape} te={te_x.shape} ({timer.lap('load')*1000:.0f} ms)")

    tr_idx, va_idx = build_split(tr_y)
    X_tr_u8, y_tr = tr_x[tr_idx], tr_y[tr_idx]
    X_va_u8, y_va = tr_x[va_idx], tr_y[va_idx]
    assert len(np.intersect1d(tr_idx, va_idx)) == 0, "划分泄漏"

    # 预处理：mu/std 只由 TRAIN 拟合（§4.3）
    std = Standardizer(mode="global", sigma_floor=0.1)
    if args.smoke:
        sub = common.subsample_stratified(np.arange(len(X_tr_u8)), y_tr, 4096, seed=SEED)
        std.fit_u8(X_tr_u8[sub])
        X_tr_u8 = X_tr_u8[sub]
        y_tr = y_tr[sub]
        sub_v = common.subsample_stratified(np.arange(len(X_va_u8)), y_va, 2048, seed=SEED)
        X_va_u8, y_va = X_va_u8[sub_v], y_va[sub_v]
    else:
        std.fit_u8(X_tr_u8)
    pre = Preprocessor(std)

    X_tr = pre.transform(X_tr_u8)          # (n,784) float32
    X_va = pre.transform(X_va_u8)
    logger.log(f"预处理完成 mu={float(std.mu):.6f} sigma={float(std.sigma):.6f} "
               f"({timer.lap('preproc')*1000:.0f} ms)")

    # 5 条独立 RNG 流（§2.10：改变 dropout 调用次数不得影响划分/打乱）
    init_rng, _split_rng, shuffle_rng, dropout_rng, _aug_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(5)
    ]
    dims = [784, 512, 256, 10]
    params = init_params(dims, init_rng, dtype=np.float32)
    state = init_opt_state(params)
    n_params = sum(v.size for v in params.values())
    logger.log(f"初始化 {dims} 参数量={n_params:,} peak_mem={common.peak_mem_mb():.0f} MB")

    keep_p = (args.keep_p, args.keep_p)
    epochs = args.epochs
    bsz = args.batch
    best = {"val_loss": np.inf, "epoch": -1}
    hist = []
    patience_left = args.patience

    for e in range(epochs):
        t0 = time.perf_counter()
        eta = cosine_lr(e, args.lr, args.lr_min, epochs)
        idx = shuffle_rng.permutation(len(X_tr))
        running, nb = 0.0, 0
        for s in range(0, len(idx), bsz):
            bi = idx[s:s + bsz]
            Xb, yb = X_tr[bi], y_tr[bi]
            logits, cache = forward(Xb, params, training=True, rng=dropout_rng, keep_p=keep_p)
            loss, dlogits = softmax_cross_entropy(logits, yb, args.l2, params)
            if not np.isfinite(loss):        # §4.10 风险④：无 BN 时 lr 过大直接 NaN
                raise RuntimeError(f"epoch {e} step {nb}: loss={loss} 非有限值，疑似 lr 过大，立即中止")
            grads = backward(dlogits, cache, params, args.l2)
            gnorm = grad_global_norm(grads)
            optimizer_step(params, grads, state, eta, kind=args.opt)
            running += loss
            nb += 1

        tr_m = evaluate(params, X_tr, y_tr, l2=args.l2)
        va_m = evaluate(params, X_va, y_va, l2=args.l2)
        dt = time.perf_counter() - t0

        # 诊断：死 ReLU 比例（§10.1）——按"跨所有样本恒为 0 的**单元**"统计。
        # 不能按逐样本统计零激活比例：MNIST 背景像素多，那样会虚高到 50%+ 而失去诊断意义。
        _, c = forward(X_va[:2048], params, training=False)
        dead = float(np.mean((c["H1"] <= 0).all(axis=0)))

        row = dict(epoch=e, lr=eta, train_data_loss=tr_m["val_data_loss"],
                   train_acc=tr_m["val_acc"], val_data_loss=va_m["val_data_loss"],
                   val_acc=va_m["val_acc"], epoch_seconds=dt, grad_global_norm=gnorm,
                   dead_relu_ratio_h1=dead, n_val=len(y_va))
        hist.append(row)
        logger.log(f"ep{e:03d} lr={eta:.2e} train_loss={row['train_data_loss']:.4f} "
                   f"train_acc={row['train_acc']:.4f} | val_loss={row['val_data_loss']:.4f} "
                   f"val_acc={row['val_acc']:.4f} | gnorm={gnorm:.2f} dead={dead:.3f} "
                   f"{dt:.1f}s mem={common.peak_mem_mb():.0f}MB")

        if va_m["val_data_loss"] < best["val_loss"] - 1e-6:
            best = {"val_loss": va_m["val_data_loss"], "epoch": e, "val_acc": va_m["val_acc"]}
            save_model(params, std, args, dims, best, extra={"epoch": e})
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0 and not args.smoke:
                logger.log(f"早停触发：epoch {e}，最佳 epoch {best['epoch']} val_loss={best['val_loss']:.4f}")
                break

    # ---------------- 收尾 ----------------
    # 恢复最佳 checkpoint 后再评估（§2.6 骨架末行："恢复最佳 checkpoint"）。
    # 不恢复会导致 model/ 存的是 val_loss 最低那轮、而报告的是最后一轮的数值 —— 两者不一致。
    best_path = os.path.join(HERE, "model", "params.npz")
    if os.path.exists(best_path):
        z = np.load(best_path, allow_pickle=False)
        for k in params:
            params[k] = z[k].astype(np.float32)
        logger.log(f"已恢复最佳 checkpoint（epoch {best['epoch']}, val_loss={best['val_loss']:.4f}）")
    else:
        logger.log("⚠️ 未找到最佳 checkpoint，使用最后一轮参数（不应发生）")

    pred_va = predict_batch(params, X_va)
    cm = common.confusion_matrix(pred_va, y_va)
    final = dict(val_acc=float(np.mean(pred_va == y_va)), val_err=int(np.sum(pred_va != y_va)),
                 n_val=len(y_va), best_val_loss=best["val_loss"], best_epoch=best["epoch"],
                 epochs_run=len(hist), total_sec=sum(r["epoch_seconds"] for r in hist),
                 peak_mem_mb=common.peak_mem_mb(), n_params=n_params)

    with open(os.path.join(HERE, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    np.savez_compressed(os.path.join(HERE, "curves.npz"),
                        train_loss=np.array([r["train_data_loss"] for r in hist]),
                        val_loss=np.array([r["val_data_loss"] for r in hist]),
                        train_acc=np.array([r["train_acc"] for r in hist]),
                        val_acc=np.array([r["val_acc"] for r in hist]),
                        lr=np.array([r["lr"] for r in hist]))
    wrong = np.flatnonzero(pred_va != y_va)
    np.savez_compressed(os.path.join(HERE, "val_errors.npz"),
                        idx=va_idx[wrong], pred=pred_va[wrong], true=y_va[wrong])
    np.savez_compressed(os.path.join(HERE, "cm.npz"), cm=cm)

    logger.log(f"最终 val_acc={final['val_acc']:.4f} 错误 {final['val_err']}/{final['n_val']} "
               f"best@{final['best_epoch']} 总耗时 {final['total_sec']/60:.1f} min "
               f"峰值内存 {final['peak_mem_mb']:.0f} MB")
    logger.log(f"最常见混淆对：{common.top_confusions(cm, 5)}")
    common.dump_json(os.path.join(HERE, "run_summary.json"), final)
    logger.close()
    print(json.dumps(final, ensure_ascii=False, indent=2))
    return final


# --------------------------------------------------------------------------
# 持久化（§4.3 清单）
# --------------------------------------------------------------------------
def save_model(params, standardizer, args, dims, best, extra=None):
    d = os.path.join(HERE, "model")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "params.npz"), **params)   # allow_pickle=False 默认
    standardizer.save(os.path.join(d, "standardizer.npz"))
    meta = dict(
        route="02_mlp", plan="B_Shallow-Plain", layer_dims=dims,
        mu_train=float(standardizer.mu), std_train=float(standardizer.sigma),
        standardize_mode=standardizer.mode,
        polarity_rule="border2px_mean > center20x20_mean → 反相",
        preproc_version="02mlp_b_v1",
        dropout_keep_p=args.keep_p, label_order=list(range(10)),
        seed=SEED, val_frac=0.2, n_train=None, n_val=None,
        hyperparams=dict(opt=args.opt, lr=args.lr, lr_min=args.lr_min, l2=args.l2,
                         batch=args.batch, epochs=args.epochs, patience=args.patience),
        best=best, extra=extra or {},
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      platform=platform.platform()),
    )
    common.dump_json(os.path.join(d, "metadata.json"), meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="冒烟：小样本 2 epoch")
    p.add_argument("--opt", default="adam", choices=["adam", "momentum"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--keep-p", type=float, default=0.90)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    if args.smoke:
        args.epochs = 2
        args.patience = 999
    print(f"[args] {vars(args)}")
    train(args)


if __name__ == "__main__":
    main()
