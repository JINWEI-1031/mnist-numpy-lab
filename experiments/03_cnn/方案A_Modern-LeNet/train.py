"""路线 03 / 方案 A「Modern-LeNet」训练脚本 —— 文档 §3.6 超参 + §1.4/§1.3 损失与优化器。

默认超参即文档 §3.6 的建议值（L0 原样，不夹带私改）：
    Adam(β1=0.9, β2=0.999) / lr 3e-4 / batch 64 / epochs 20 / wd 1e-4 (decoupled) /
    dropout p=0.3 (keep_p=0.7) / 通道 32-64 / 增强 ×1（--aug 0，见下）/ 去斜开 / He 初始化

**本轮两处"文档未指定、由本脚本选定"的默认值**（写进 metadata，报告须交代）：
  1. `--monitor val_acc`：文档 §3.6 只说"早停 patience=5"，未指定监视量。
     路线 02 实测：12k val 上 val_loss 抖动 28%，而 val_acc 的标准误只有 0.11 个百分点
     ⇒ val_loss 是噪声大得多的监视量，故默认监视 val_acc。
  2. `--schedule step`：文档 §3.6 主推 StepLR（ep10 ×0.5、ep15 ×0.5），余弦是备选。

⚠ **增强默认关闭（--aug 0）**：Q2「几何增强是否允许」未向助教确认（项目规范 §0：
   确认前不得使用）。`augment.py` 已实现并自检通过，`--aug 2` 可启用，但在 Q2 答复前
   任何启用增强的运行都不算 L0。

**随机流口径（速查表 10.10）**：划分恒用 SEED=20241005（与路线 01/02 逐位一致，
`common.assert_cross_route_split` 开工即炸）；`--seed` 只换 init / shuffle / dropout 三条流
（SeedSequence 派生），**不动划分**。

依赖：numpy + 标准库。
"""

import argparse
import json
import os
import pickle
import time

import numpy as np

import common as C
from augment import make_augmented
from elastic import make_augmented_mixed
from cnn import PRESETS, backward, build_indices, count_params, evaluate, forward, init_params
from loss import softmax_cross_entropy
from optim import init_opt_state, optimizer_step, step_lr
from preprocess import Preprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PATH = os.path.join(HERE, "split_idx.npz")


def cosine_lr(epoch, epochs, lr0, lr_min=1e-5):
    t = min(epoch, epochs) / max(epochs, 1)
    return lr_min + 0.5 * (lr0 - lr_min) * (1.0 + np.cos(np.pi * t))


# --------------------------------------------------------------------------
# 断点续训：本环境下长任务会被回收（已实测两次），故每次 epoch 末落盘完整状态
# --------------------------------------------------------------------------
def save_state(run_dir, params, opt, rngs, epoch, best):
    d = {f"p_{k}": v for k, v in params.items()}
    for k, v in opt.items():
        if k == "t":
            continue
        d[f"o_{k}"] = v
    d["opt_t"] = np.int64(opt["t"])
    d["epoch_done"] = np.int64(epoch)          # 已完成到第几个 epoch（1-based）
    d["best_score"] = np.float64(best["score"])
    d["best_epoch"] = np.int64(best["epoch"])
    d["best_val_acc"] = np.float64(best["val_acc"])
    d["best_val_loss"] = np.float64(best["val_loss"])
    np.savez(os.path.join(run_dir, "last_state.npz"), **d)
    with open(os.path.join(run_dir, "rng_state.pkl"), "wb") as f:
        pickle.dump({"rngs": [r.bit_generator.state for r in rngs]}, f)


def load_state(run_dir, params, opt, rngs):
    z = np.load(os.path.join(run_dir, "last_state.npz"))
    for k in z.files:
        if k.startswith("p_"):
            params[k[2:]] = z[k]
        elif k.startswith("o_"):
            opt[k[2:]] = z[k]
    opt["t"] = int(z["opt_t"])
    best = dict(score=float(z["best_score"]), epoch=int(z["best_epoch"]),
                val_acc=float(z["best_val_acc"]), val_loss=float(z["best_val_loss"]))
    epoch_done = int(z["epoch_done"])
    with open(os.path.join(run_dir, "rng_state.pkl"), "rb") as f:
        st = pickle.load(f)
    for r, s in zip(rngs, st["rngs"]):
        r.bit_generator.state = s
    return epoch_done, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="M", choices=sorted(PRESETS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--keep-p", type=float, default=0.7)      # dropout p = 0.3
    ap.add_argument("--aug", type=int, default=0, help="0=关闭（默认，Q2 未答复）；2=每张 2 份仿射副本")
    ap.add_argument("--aug-seed", type=int, default=20241005)
    ap.add_argument("--aug-mode", default="affine", choices=["affine", "elastic"],
                    help="affine=与 A-04 逐字相同（默认）；elastic=第 2 份副本额外叠加弹性形变")
    ap.add_argument("--elastic-sigma", type=float, default=5.0,
                    help="弹性形变的空间尺度 σ（像素）")
    ap.add_argument("--elastic-alpha", type=float, default=1.0,
                    help="弹性形变强度 = **位移场 std（像素）**，不是 Simard 口径的 α；"
                         "换算见 elastic.simard_alpha_doc（α_simard=34 ⇔ 本口径 ≈1.0 px）")
    ap.add_argument("--seed", type=int, default=20241005, help="只换 init/shuffle/dropout 三条流")
    ap.add_argument("--schedule", default="step", choices=["step", "cosine"])
    ap.add_argument("--monitor", default="val_acc", choices=["val_acc", "val_loss"])
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=0)
    ap.add_argument("--deskew", type=int, default=1)
    ap.add_argument("--centering", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help=">0：分层抽该数量的 train 做冒烟")
    ap.add_argument("--smoke-val", type=int, default=0, help=">0：分层抽该数量的 val")
    ap.add_argument("--exp-id", default="EXP-03-A-XX")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", action="store_true",
                    help="从 <run>/last_state.npz 续跑（含 Adam 状态与三条随机流）")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help=">0：本进程跑到该时长后保存状态并优雅退出（分段跑用，避免被环境回收丢进度）")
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
        tr_idx = C.subsample_stratified(tr_idx, tr_y, args.smoke)
    if args.smoke_val:
        va_idx = C.subsample_stratified(va_idx, tr_y, args.smoke_val)
    Xtr_u8, ytr = tr_x[tr_idx], tr_y[tr_idx]
    Xva_u8, yva = tr_x[va_idx], tr_y[va_idx]
    log.log(f"数据：train {len(tr_idx)} / val {len(va_idx)}（split seed {C.SEED}）")

    # ---------------- 预处理（μ/σ 只由 train 拟合） ----------------
    pre = Preprocessor(deskew=bool(args.deskew), centering=bool(args.centering))
    mu, sigma = pre.fit(Xtr_u8)
    log.log(f"预处理拟合：mu={mu:.6f} sigma={sigma:.6f}（只由 {len(tr_idx)} 张 train 拟合）")

    if args.aug > 0:
        # 增强在 ④ 之后、⑥ 之前：先在 [0,1] 上生成副本，再与原始 uint8 一起走完整管线
        x01 = Preprocessor._to01(Xtr_u8)
        t_aug = time.perf_counter()
        if args.aug_mode == "elastic":
            # EXP-03-A-06：第 2 份副本（index 1）在仿射之上叠加弹性形变。
            # copy0 的仿射参数采样顺序与 affine 模式**完全相同** ⇒ copy0 与 A-04 逐位一致（自测已证），
            # 变更点严格收敛到"copy1 是否叠加弹性场"。
            aug_u8, src_idx = make_augmented_mixed(
                x01, seed=args.aug_seed, sigma=args.elastic_sigma, alpha=args.elastic_alpha,
                n_copies=args.aug, elastic_copies=(1,))
            log.log(f"增强（elastic）：×{args.aug}（copy1 叠加弹性 σ={args.elastic_sigma} "
                    f"位移std={args.elastic_alpha}px）→ train 样本 {len(Xtr_u8)} → "
                    f"{len(Xtr_u8) + len(aug_u8)}；生成耗时 {time.perf_counter() - t_aug:.1f} s")
        else:
            aug_u8, src_idx = make_augmented(x01, seed=args.aug_seed, n_copies=args.aug)
            log.log(f"增强（affine）：×{args.aug} → train 样本 {len(Xtr_u8)} → "
                    f"{len(Xtr_u8) + len(aug_u8)}；生成耗时 {time.perf_counter() - t_aug:.1f} s")
        Xtr_u8_all = np.concatenate([Xtr_u8, aug_u8], axis=0)
        ytr_all = np.concatenate([ytr, ytr[src_idx]], axis=0)
        del x01, aug_u8
    else:
        Xtr_u8_all, ytr_all = Xtr_u8, ytr

    Xtr = pre.transform(Xtr_u8_all)
    Xva = pre.transform(Xva_u8)
    log.log(f"预处理完成：Xtr {Xtr.shape} {Xtr.nbytes / 1024 ** 2:.0f} MB；"
            f"Xva {Xva.shape}（耗时 {time.perf_counter() - t_start:.1f} s）")

    # ---------------- 三条随机流（划分固定，只换这三条） ----------------
    ss = np.random.SeedSequence(args.seed)
    rng_init, rng_shuffle, rng_drop = (np.random.default_rng(s) for s in ss.spawn(3))
    params = init_params(args.variant, rng=rng_init)
    indices = build_indices(args.variant)
    opt = init_opt_state(params)
    n_params, n_running = count_params(params)
    log.log(f"模型 {args.variant}：可训练参数 {n_params}（+ running 统计 {n_running}）")

    # ---------------- 训练 ----------------
    curve = C.CurveLogger(os.path.join(run_dir, "curves.csv"), append=args.resume)
    best = {"score": -np.inf if args.monitor == "val_acc" else np.inf,
            "epoch": -1, "val_acc": 0.0, "val_loss": 0.0}
    best_path = os.path.join(run_dir, "best_params.npz")

    start_epoch = 0
    rngs = (rng_init, rng_shuffle, rng_drop)
    if args.resume:
        if not os.path.exists(os.path.join(run_dir, "last_state.npz")):
            raise FileNotFoundError(f"--resume 但 {run_dir}/last_state.npz 不存在")
        start_epoch, best = load_state(run_dir, params, opt, rngs)
        log.log(f"续跑：恢复至已完成 ep{start_epoch}（best@{best['epoch']} "
                f"val_acc={best['val_acc']:.4f}，Adam t={opt['t']}，三条随机流已还原）")

    n = len(Xtr)
    stopped = None
    hist = []
    last_epoch = start_epoch

    for ep in range(start_epoch, args.epochs):
        t_ep = time.perf_counter()
        lr = step_lr(ep, args.lr) if args.schedule == "step" else cosine_lr(ep, args.epochs, args.lr)
        perm = rng_shuffle.permutation(n)
        loss_sum, correct, seen = 0.0, 0, 0
        for s in range(0, n, args.batch):
            idx_b = perm[s:s + args.batch]
            Xb, yb = Xtr[idx_b], ytr_all[idx_b]
            logits, cache = forward(Xb, params, training=True, rng=rng_drop,
                                    keep_p=args.keep_p, indices=indices, variant=args.variant)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(dlogits, cache, params)
            optimizer_step(params, grads, opt, lr, weight_decay=args.wd, kind="adam")
            m = len(idx_b)
            loss_sum += loss * m
            correct += int(np.sum(logits.argmax(axis=1) == yb))
            seen += m
        train_loss, train_acc = loss_sum / seen, correct / seen

        ev = evaluate(params, Xva, yva, batch_size=1024, variant=args.variant, indices=indices)
        ep_sec = time.perf_counter() - t_ep
        curve.log(epoch=ep + 1, lr=lr, train_loss=f"{train_loss:.6f}", train_acc=f"{train_acc:.6f}",
                  val_loss=f"{ev['val_loss']:.6f}", val_acc=f"{ev['val_acc']:.6f}",
                  val_err=f"{ev['val_err']:.6f}", n_train_seen=seen,
                  epoch_sec=f"{ep_sec:.2f}", cum_sec=f"{time.perf_counter() - t_start:.1f}",
                  peak_mem_mb=f"{C.peak_mem_mb():.0f}")
        hist.append((ep + 1, ev["val_acc"], ev["val_loss"]))
        last_epoch = ep + 1
        log.log(f"ep{ep + 1:3d} lr={lr:.2e} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"| val_loss={ev['val_loss']:.4f} val_acc={ev['val_acc']:.4f} "
                f"({ep_sec:.1f}s, peak {C.peak_mem_mb():.0f}MB)")

        score = ev["val_acc"] if args.monitor == "val_acc" else -ev["val_loss"]
        better = score > best["score"] if args.monitor == "val_acc" else score > best["score"]
        if better:
            best.update(score=score, epoch=ep + 1, val_acc=ev["val_acc"], val_loss=ev["val_loss"])
            np.savez(best_path, **params)

        # 每 epoch 末落盘完整状态：本环境长进程会被回收，不落盘就会丢进度
        save_state(run_dir, params, opt, rngs, ep + 1, best)

        # 早停（只决定何时 break，不改任何参数更新）
        if args.patience > 0 and (ep + 1) >= args.min_epochs:
            no_better = (ep + 1) - best["epoch"]
            if no_better >= args.patience:
                stopped = ep + 1
                log.log(f"早停触发：已 {no_better} 个 epoch 未刷新 {args.monitor}（best@{best['epoch']}）")
                break

        # 时间预算（分段跑）：优雅退出，下次 --resume 继续
        if args.max_seconds > 0 and (time.perf_counter() - t_start) > args.max_seconds:
            stopped = "time-budget"
            log.log(f"时间预算到（{time.perf_counter() - t_start:.0f}s）：已保存 ep{ep + 1} 完整状态，优雅退出")
            break

    curve.close()

    if stopped == "time-budget":
        log.log(f"本段结束，进度 {last_epoch}/{args.epochs} epoch；下次用 --resume 继续")
        log.close()
        return

    # ---------------- 恢复最佳 ckpt → 最终评估 ----------------
    z = np.load(best_path)
    params = {k: z[k] for k in z.files}
    fin = evaluate(params, Xva, yva, batch_size=1024, variant=args.variant, indices=indices)
    from cnn import predict_batch
    yhat = predict_batch(params, Xva, batch_size=1024, variant=args.variant, indices=indices)
    cm = C.confusion_matrix(yhat, yva)
    err_idx = np.flatnonzero(yhat != yva)
    np.savez(os.path.join(run_dir, "cm.npz"), cm=cm)
    np.savez(os.path.join(run_dir, "val_errors.npz"), val_idx=va_idx[err_idx],
             pred=yhat[err_idx], true=yva[err_idx])

    # ---------------- 产物落盘 ----------------
    model_dir = os.path.join(run_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    np.savez(os.path.join(model_dir, "params.npz"), **params)
    pre.save(os.path.join(model_dir, "preproc.npz"))
    meta = dict(
        exp_id=args.exp_id, route="03", scheme="A", variant=args.variant,
        level="L0", change_point="L0 首版（预处理 + 训练脚本落地）",
        seed=args.seed, split_seed=C.SEED, split="48k/12k",
        n_train=len(Xtr), n_val=len(Xva),
        val_acc=fin["val_acc"], val_err_n=int(len(err_idx)), val_loss=fin["val_loss"],
        best_epoch=best["epoch"], epochs_run=last_epoch,
        early_stopped=stopped, monitor=args.monitor, patience=args.patience,
        lr=args.lr, batch=args.batch, wd=args.wd, keep_p=args.keep_p,
        aug=args.aug, aug_mode=args.aug_mode,
        elastic_sigma=(args.elastic_sigma if args.aug_mode == "elastic" else None),
        elastic_alpha=(args.elastic_alpha if args.aug_mode == "elastic" else None),
        schedule=args.schedule, deskew=bool(args.deskew),
        centering=bool(args.centering), params=n_params, running_stats=n_running,
        train_sec=time.perf_counter() - t_start, peak_mem_mb=C.peak_mem_mb(),
        mu=mu, sigma=sigma, preproc=pre.config(),
    )
    C.dump_json(os.path.join(run_dir, "run_summary.json"), meta)
    C.append_summary(os.path.join(HERE, "summary.csv"), dict(
        exp_id=args.exp_id, route="03", scheme="A", variant=args.variant, level="L0",
        change_point="L0 首版", seed=args.seed, split="48k/12k",
        n_train=len(Xtr), n_val=len(Xva), val_acc=fin["val_acc"], val_err_n=int(len(err_idx)),
        val_loss=fin["val_loss"], best_epoch=best["epoch"], epochs=len(hist),
        batch=args.batch, lr=args.lr, wd=args.wd, dropout=1.0 - args.keep_p, aug=args.aug,
        params=n_params, train_sec=f"{time.perf_counter() - t_start:.1f}",
        peak_mem_mb=f"{C.peak_mem_mb():.0f}",
        note=("smoke" if args.smoke else "") + (f" 早停@{stopped}" if stopped else ""),
    ))

    log.log(f"完成：best@{best['epoch']} val_acc={fin['val_acc']:.4f} 错误 {len(err_idx)}/{len(yva)}；"
            f"总耗时 {time.perf_counter() - t_start:.1f} s，峰值 {C.peak_mem_mb():.0f} MB")
    log.log("top 混淆对：" + str(C.top_confusions(cm, 5)))
    log.close()


if __name__ == "__main__":
    main()
