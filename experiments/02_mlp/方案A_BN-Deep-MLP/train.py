"""路线 02 / 方案 A「BN-Deep-MLP」训练脚本 —— 02 文档 §3 全套默认值（L0 落地，禁止夹带私改）。

方案来源：`refs/expert_reports/02_mlp_solutions.md`
    §3.1 结构表 / §3.2 反向传播 / §3.3 优化器·正则·初始化·调度 / §3.4 预处理 /
    §3.6 数据增强（不做）/ §3.7 超参表与早停 / §2.5 余弦调度 / §2.10 可复现 / §2.11 持久化

**与文档的唯一偏离（沿用方案 B 已拍板口径，非夹带私改）：**
    文档 §3.7 写 `seed=20261005` + 55k/5k 划分；本实现改用 **seed=20241005 + 48k/12k**（val_frac=0.2），
    与路线 01 三方案及路线 02 方案 B 完全同口径，保证跨路线 val_acc 可直接横向比较。
    代码内用 assert 与路线 01 落盘的 split_idx.npz 逐位比对来锁死。

L0 默认超参（文档原值）：dims=[784,512,256,128,10]、隐藏块 Affine→BN→ReLU、
仅第 2 块后 Inverted Dropout(keep_p=0.90)、He 初始化、自实现 Adam(β1=0.9,β2=0.999,ε=1e-8)、
η0=7e-4 + 1 epoch 线性 warm-up(从 η0/10) + 余弦→η_min=1e-5、L2 λ=5e-5、
B=128、E=60（硬上限 80）、早停 patience=8（监视 VAL loss）、BN eps=1e-5 / EMA m=0.9。
不做数据增强（§3.6）。

用法：
    python train.py --smoke          # 冒烟：小样本 2 epoch，跑通全链路
    python train.py                  # 全量 L0
    python train.py --lr 3e-4        # L1 单变量调参（一次只改一个）
    python train.py --monitor val_acc --patience 10 --seed 1234   # 换种子复跑

**后加的四个开关（默认值 = 本文件首版行为，保证 EXP-02-A-02 可复现）：**
    --monitor val_loss|val_acc   早停与 checkpoint 选择的监视量（默认 val_loss）
    --min-epochs N               前 N 个 epoch 不允许早停（默认 0，即不设下限）
    --cosine-epochs E            余弦周期（默认 0 → 取 --epochs）
    --seed S                     训练随机种子（默认 20241005），见下方「换种子口径」
    前三者用于「早停 × 余弦周期冲突」的 L1 归因实验（EXP-02-A-04..08）；
    默认组合下所有分支与首版逐字等价，已由冒烟比对验证。

**★ 换种子的口径（EXP-02-A-03 三种子复跑拍板，必须遵守）：**
    **划分固定、只换三条流。** `--seed` 只影响 init / shuffle / dropout 三条 RNG 流；
    数据划分 **始终** 用模块常量 SEED=20241005（48k/12k），并照旧与路线 01 的
    split_idx.npz 逐位比对。
    理由：若换种子同时换划分，测到的方差 = 初始化方差 + 划分方差，两者无法分离，
    且三个种子的 val_acc 不再可比（分母不是同一批样本）。固定划分后测到的是纯粹的
    "初始化 + mini-batch 顺序"稳定性，这正是文档 §3.7 第 7 步想问的问题
    （"这个配置稳不稳"，而不是"换一批验证集行不行"）。
    代价：结论不能外推到"划分鲁棒性"，若需要须另跑一组换划分的实验。
"""

import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from mlp import (BN_EPS, BN_MOMENTUM, evaluate, forward, grad_global_norm,  # noqa: E402
                 init_opt_state, init_params, lr_at, optimizer_step,
                 predict_batch, softmax_cross_entropy, backward)
from preprocess import Preprocessor, Standardizer  # noqa: E402

# 路线 01 落盘的划分索引（跨路线同口径的锚点）
REF_SPLIT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "experiments", "01_classical_ml", "方案B_Softmax", "split_idx.npz")

SEED = 20241005          # **划分锚点 seed**：恒定，与路线 01 / 方案 B 同口径，不随 --seed 变化
EPOCH_CAP = 80           # §3.7「最多 80 epoch」的硬上限
DIMS = [784, 512, 256, 128, 10]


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
        print(f"[split] 与路线 01 split_idx.npz 逐位一致 OK  train={len(tr_idx)} val={len(va_idx)}")
    else:
        print(f"[split] 未找到路线 01 锚点 {REF_SPLIT}，无法校验跨路线一致性")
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

    # 预处理：mu/std 只由 TRAIN 拟合（§3.4）
    std = Standardizer(mode="global", sigma_floor=0.1)
    if args.smoke:
        sub = common.subsample_stratified(np.arange(len(X_tr_u8)), y_tr, 4096, seed=SEED)
        std.fit_u8(X_tr_u8[sub])
        X_tr_u8, y_tr = X_tr_u8[sub], y_tr[sub]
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
    # ★ 用 args.seed 而非 SEED：划分已由 build_split(SEED) 固定，这里只换 init/shuffle/dropout
    init_rng, _split_rng, shuffle_rng, dropout_rng, _aug_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(5)
    ]
    logger.log(f"[seed] train_seed={args.seed}（init/shuffle/dropout 三条流）；"
               f"split_seed={SEED}（划分固定，已与路线 01 逐位比对）")
    params = init_params(DIMS, init_rng, dtype=np.float32)
    state = init_opt_state(params)
    n_params = sum(params[k].size for k in params if not k.startswith("running"))
    logger.log(f"初始化 {DIMS} 可训练参数量={n_params:,} peak_mem={common.peak_mem_mb():.0f} MB")

    epochs = min(args.epochs, EPOCH_CAP)
    bsz = args.batch
    cosine_epochs = args.cosine_epochs if args.cosine_epochs else args.epochs
    # 监视量：统一转成"越大越好"，使 ckpt 选择与早停计数共用同一判据
    monitor_better = (lambda m: m["val_acc"]) if args.monitor == "val_acc" \
        else (lambda m: -m["val_data_loss"])
    best = {"mon": -np.inf, "epoch": -1, "val_acc": -1.0, "val_loss": np.inf}
    hist = []
    patience_left = args.patience

    for e in range(epochs):
        t0 = time.perf_counter()
        idx = shuffle_rng.permutation(len(X_tr))
        running, nb, gnorm = 0.0, 0, 0.0
        for s in range(0, len(idx), bsz):
            prog = e + s / len(idx)                    # 带小数的 epoch 进度 → warm-up 在 epoch 内部线性
            eta = lr_at(prog, args.lr, args.lr_min, cosine_epochs,
                        warmup_epochs=args.warmup)
            bi = idx[s:s + bsz]
            Xb, yb = X_tr[bi], y_tr[bi]
            logits, cache = forward(Xb, params, training=True, rng=dropout_rng,
                                    keep_p=args.keep_p, eps=args.bn_eps,
                                    momentum=args.bn_momentum)
            loss, dlogits = softmax_cross_entropy(logits, yb, args.l2, params)
            if not np.isfinite(loss):
                raise RuntimeError(f"epoch {e} step {nb}: loss={loss} 非有限值，立即中止")
            grads = backward(dlogits, cache, params, args.l2)
            gnorm = grad_global_norm(grads)
            optimizer_step(params, grads, state, eta, kind=args.opt)
            running += loss
            nb += 1

        tr_m = evaluate(params, X_tr, y_tr, l2=args.l2, eps=args.bn_eps, momentum=args.bn_momentum)
        va_m = evaluate(params, X_va, y_va, l2=args.l2, eps=args.bn_eps, momentum=args.bn_momentum)
        dt = time.perf_counter() - t0

        # 诊断：死 ReLU 比例（§10.1）——按"跨所有样本恒为 0 的**单元**"统计
        _, c = forward(X_va[:2048], params, training=False, eps=args.bn_eps,
                       momentum=args.bn_momentum)
        dead = {l: float(np.mean((c[f"H{l}"] <= 0).all(axis=0))) for l in (1, 2, 3)}

        row = dict(epoch=e, lr=eta, train_data_loss=tr_m["val_data_loss"],
                   train_acc=tr_m["val_acc"], val_data_loss=va_m["val_data_loss"],
                   val_acc=va_m["val_acc"], epoch_seconds=dt, grad_global_norm=gnorm,
                   dead_relu_h1=dead[1], dead_relu_h2=dead[2], dead_relu_h3=dead[3],
                   n_val=len(y_va))
        hist.append(row)
        logger.log(f"ep{e:03d} lr={eta:.2e} train_loss={row['train_data_loss']:.4f} "
                   f"train_acc={row['train_acc']:.4f} | val_loss={row['val_data_loss']:.4f} "
                   f"val_acc={row['val_acc']:.4f} | gnorm={gnorm:.2f} "
                   f"dead={dead[1]:.3f}/{dead[2]:.3f}/{dead[3]:.3f} "
                   f"{dt:.1f}s mem={common.peak_mem_mb():.0f}MB")

        mon = monitor_better(va_m)
        if mon > best["mon"] + 1e-6:
            best = {"mon": mon, "epoch": e,
                    "val_acc": va_m["val_acc"], "val_loss": va_m["val_data_loss"]}
            save_model(params, std, args, DIMS, best, extra={"epoch": e})
            patience_left = args.patience
        else:
            patience_left -= 1
            # min_epochs：至少跑满 N 个 epoch 才允许早停（避免余弦主体未走完就停手）
            if patience_left <= 0 and (e + 1) >= max(args.min_epochs, 1) and not args.smoke:
                logger.log(f"早停触发：epoch {e}，最佳 epoch {best['epoch']} "
                           f"{args.monitor}={best['mon'] if args.monitor == 'val_acc' else best['val_loss']:.4f}")
                break

    # ---------------- 收尾 ----------------
    # 恢复最佳 checkpoint 后再评估（§2.6 骨架末行）。不恢复会导致 model/ 与报告数值不一致。
    best_path = os.path.join(HERE, "model", "params.npz")
    if os.path.exists(best_path):
        z = np.load(best_path, allow_pickle=False)
        for k in params:
            params[k] = z[k].astype(np.float32)
        logger.log(f"已恢复最佳 checkpoint（epoch {best['epoch']}, val_loss={best['val_loss']:.4f}）")
    else:
        logger.log("未找到最佳 checkpoint，使用最后一轮参数（不应发生）")

    pred_va = predict_batch(params, X_va, eps=args.bn_eps, momentum=args.bn_momentum)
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
# 持久化（§2.11 清单 / §3.4 目录结构）
# --------------------------------------------------------------------------
def save_model(params, standardizer, args, dims, best, extra=None):
    d = os.path.join(HERE, "model")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "params.npz"), **params)   # allow_pickle=False 默认
    standardizer.save(os.path.join(d, "standardizer.npz"))
    meta = dict(
        route="02_mlp", plan="A_BN-Deep-MLP", layer_dims=dims,
        block_order="Affine->BN->ReLU (l=1..3); Inverted Dropout only after block 2",
        mu_train=float(standardizer.mu), std_train=float(standardizer.sigma),
        standardize_mode=standardizer.mode,
        polarity_rule="border2px_mean > center20x20_mean -> invert",
        preproc_version="02mlp_a_v1",
        dropout_keep_p=args.keep_p, dropout_position="after block 2",
        label_order=list(range(10)),
        seed=args.seed, split_seed=SEED, val_frac=0.2,
        hyperparams=dict(opt=args.opt, lr=args.lr, lr_min=args.lr_min, l2=args.l2,
                         batch=args.batch, epochs=args.epochs, epoch_cap=EPOCH_CAP,
                         patience=args.patience, monitor=args.monitor,
                         min_epochs=args.min_epochs,
                         cosine_epochs=(args.cosine_epochs or args.epochs),
                         warmup_epochs=args.warmup,
                         bn_eps=args.bn_eps, bn_momentum=args.bn_momentum,
                         init="he", augmentation=False, pca=False, deskew=False),
        best=best, extra=extra or {},
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      platform=platform.platform()),
    )
    common.dump_json(os.path.join(d, "metadata.json"), meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="冒烟：小样本 2 epoch")
    p.add_argument("--opt", default="adam", choices=["adam", "momentum"])
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--l2", type=float, default=5e-5)
    p.add_argument("--keep-p", type=float, default=0.90)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--monitor", default="val_loss", choices=["val_loss", "val_acc"],
                   help="早停与 checkpoint 选择的监视量（默认 val_loss = 首版行为）")
    p.add_argument("--min-epochs", type=int, default=0,
                   help="至少跑满 N 个 epoch 才允许早停（默认 0 = 不设下限）")
    p.add_argument("--cosine-epochs", type=int, default=0,
                   help="余弦周期（默认 0 = 取 --epochs）")
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=SEED,
                   help="训练种子：只影响 init/shuffle/dropout 三条流；数据划分恒用 SEED=20241005")
    p.add_argument("--bn-eps", type=float, default=BN_EPS)
    p.add_argument("--bn-momentum", type=float, default=BN_MOMENTUM)
    args = p.parse_args()
    if args.smoke:
        args.epochs = 2
        args.patience = 999
    print(f"[args] {vars(args)}")
    train(args)


if __name__ == "__main__":
    main()
