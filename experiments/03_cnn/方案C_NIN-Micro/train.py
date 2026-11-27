"""路线 03 / 方案 C「NIN-Micro」训练脚本 —— 文档 §5.6 超参 + §1.3/§1.4 损失与优化器。

**默认超参即文档 §5.6 的建议值（L0 原样，不夹带私改）：**
    Adam(β1=0.9, β2=0.999) / lr 1e-3 / 余弦退火 T=30 / batch 64 / epochs 30 /
    wd 1e-5 (decoupled) / Dropout2d p=0.2 (keep_p=0.8) / 通道 32-64 /
    增强 ×3（48k 原始 + 48k 仿射 + 48k 弹性）/ 去斜开 / He 初始化 / 7b head BN 关

**文档未指定、由本脚本选定的默认值（写进 metadata，报告须交代）：**
  1. `--monitor val_acc` + `--patience 5`：文档 §5.6 未提早停；沿用路线 03 的既有口径
     （A-03/A-04/B-03 都用 val_acc；理由见路线小结 §4.4：12k 上 val_loss 抖动大一个量级）。
  2. 余弦退火的 `lr_min = 1e-5`：文档 §5.6 只写"余弦退火 T=30"，未给下限，
     沿用方案 A `train.py::cosine_lr` 的同名参数。
  3. 弹性强度的 α 口径：文档 §5.5 写 α=10，按**文档修正 #4**（方案 A/B 已实证）走
     Simard 口径换算 ⇒ `--elastic-alpha-simard 10`（位移 std ≈ 0.29 px）。

**随机流口径（速查表 10.10）**：划分恒用 SEED=20241005（与路线 01/02/03-AB 逐位一致，
`common.assert_cross_route_split` 开工即炸）；`--seed` 只换 init / shuffle / dropout 三条流；
增强另用 `--aug-seed` 独立派生（增强是离线预生成，不进主训练流）。

依赖：numpy + 标准库。
"""

import argparse
import json
import os
import pickle
import time

import numpy as np

import common as C
from augment import make_augmented_c
from cnn import PRESETS, backward, build_indices, count_params, evaluate, forward, init_params
from elastic import simard_alpha_doc
from loss import softmax_cross_entropy
from optim import init_opt_state, optimizer_step
from preprocess import Preprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PATH = os.path.join(HERE, "split_idx.npz")

# 评估批大小：方案 A/B 用 1024，本方案**必须调小**。
# 实测（tmp/_03_C_memprofile.py）：方案 C 有 8 个卷积层（2 个 3×3 + 6 个 1×1），
# 每个 1×1 还会缓存 reshape 后的 X̃ (N·HW, C)，batch=1024 时单次前向就把峰值推高
# **+1.6 GB**（1115 → 2745 MB）；方案 A 只有 2 个卷积层，同一批大小下增量约 400 MB，
# 所以这个坑在 A/B 上没暴露。降到 256 后增量约 1/4。
# 数值不受影响：training=False 时 BN 用冻结的 running 统计、GAP 逐样本求和 ⇒
# 结果与批大小无关（只影响内存与速度）。
EVAL_BATCH = 256


def cosine_lr(epoch, epochs, lr0, lr_min=1e-5):
    """文档 §5.6：余弦退火 T=30。epoch 从 0 计起。"""
    t = min(epoch, epochs) / max(epochs, 1)
    return lr_min + 0.5 * (lr0 - lr_min) * (1.0 + np.cos(np.pi * t))


# --------------------------------------------------------------------------
# 断点续训：本环境长进程会被回收（路线 03 已实测三次），每 epoch 末落盘完整状态
# --------------------------------------------------------------------------
def save_state(run_dir, params, opt, rngs, epoch, best):
    d = {f"p_{k}": v for k, v in params.items()}
    for k, v in opt.items():
        if k == "t":
            continue
        d[f"o_{k}"] = v
    d["opt_t"] = np.int64(opt["t"])
    d["epoch_done"] = np.int64(epoch)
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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--keep-p", type=float, default=0.8)      # Dropout2d p=0.2
    ap.add_argument("--head-bn", type=int, default=0, help="1=启用 7b BN（文档默认关）")
    ap.add_argument("--aug", type=int, default=3,
                    help="总份数（含原始）：1=无增强；3=原始+仿射+弹性（文档 §5.5 默认）")
    ap.add_argument("--aug-seed", type=int, default=20241005)
    ap.add_argument("--elastic-sigma", type=float, default=5.0)
    ap.add_argument("--elastic-alpha-simard", type=float, default=10.0,
                    help="文档 §5.5 的 α（Simard 口径）；>0 时按文档修正 #4 换算成位移 std")
    ap.add_argument("--elastic-alpha", type=float, default=0.0,
                    help="直接给位移场 std（像素）；仅当 --elastic-alpha-simard<=0 时生效")
    ap.add_argument("--seed", type=int, default=20241005, help="只换 init/shuffle/dropout 三条流")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "step"])
    ap.add_argument("--monitor", default="val_acc", choices=["val_acc", "val_loss"])
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=0)
    ap.add_argument("--deskew", type=int, default=1)
    ap.add_argument("--centering", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help=">0：分层抽该数量的 train 做冒烟")
    ap.add_argument("--smoke-val", type=int, default=0, help=">0：分层抽该数量的 val")
    ap.add_argument("--smoke-epochs", type=int, default=0, help=">0：冒烟只跑这么多 epoch")
    ap.add_argument("--eval-every", type=int, default=1, help="每几个 epoch 评估一次 val")
    ap.add_argument("--exp-id", default="EXP-03-C-XX")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help=">0：本进程跑到该时长后保存状态并优雅退出（分段跑，避免被环境回收）")
    args = ap.parse_args()

    run_dir = args.out or os.path.join(HERE, "runs", args.exp_id)
    os.makedirs(run_dir, exist_ok=True)
    log = C.Logger(os.path.join(run_dir, "log.txt"))
    t_start = time.perf_counter()

    # ---------------- 弹性强度的 α 口径换算（文档修正 #4） ----------------
    if args.elastic_alpha_simard > 0:
        alpha_std = simard_alpha_doc(args.elastic_alpha_simard, args.elastic_sigma)
        alpha_desc = (f"Simard α={args.elastic_alpha_simard:g} ⇒ 位移 std {alpha_std:.4f} px")
    else:
        alpha_std = args.elastic_alpha
        alpha_desc = f"直接给定位移 std {alpha_std:.4f} px"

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

    # ---------------- 预处理（μ/σ 只由 train 拟合；与方案 A 逐字同口径） ----------------
    pre = Preprocessor(deskew=bool(args.deskew), centering=bool(args.centering))
    mu, sigma = pre.fit(Xtr_u8)
    log.log(f"预处理拟合：mu={mu:.6f} sigma={sigma:.6f}（只由 {len(tr_idx)} 张 train 拟合）")

    if args.aug > 1:
        n_extra = args.aug - 1                      # 3 ⇒ 2 份副本：仿射 + 弹性
        x01 = Preprocessor._to01(Xtr_u8)
        t_aug = time.perf_counter()
        aug_u8, src_idx = make_augmented_c(
            x01, seed=args.aug_seed, n_extra=n_extra, sigma=args.elastic_sigma,
            alpha=alpha_std, elastic_copies=(1,))
        n_ela = len(Xtr_u8) if n_extra >= 2 else 0
        log.log(f"增强（§5.5 ×{args.aug}）：仿射 {len(Xtr_u8)} + 弹性 {n_ela} "
                f"（{alpha_desc}，σ={args.elastic_sigma:g}）→ 训练样本 {len(Xtr_u8)} → "
                f"{len(Xtr_u8) + len(aug_u8)}；生成耗时 {time.perf_counter() - t_aug:.1f} s")
        Xtr_u8_all = np.concatenate([Xtr_u8, aug_u8], axis=0)
        ytr_all = np.concatenate([ytr, ytr[src_idx]], axis=0)
        del x01, aug_u8
    else:
        Xtr_u8_all, ytr_all = Xtr_u8, ytr
        log.log("增强：关（--aug 1）")

    Xtr = pre.transform(Xtr_u8_all)
    Xva = pre.transform(Xva_u8)
    log.log(f"预处理完成：Xtr {Xtr.shape} {Xtr.nbytes / 1024 ** 2:.0f} MB；"
            f"Xva {Xva.shape}（耗时 {time.perf_counter() - t_start:.1f} s）")

    # ---------------- 三条随机流（划分固定，只换这三条） ----------------
    ss = np.random.SeedSequence(args.seed)
    rng_init, rng_shuffle, rng_drop = (np.random.default_rng(s) for s in ss.spawn(3))
    params = init_params(args.variant, rng=rng_init, head_bn=bool(args.head_bn))
    indices = build_indices(args.variant)
    opt = init_opt_state(params)
    n_params, n_running = count_params(params)
    log.log(f"模型 {args.variant}：可训练参数 {n_params}（+ running 统计 {n_running}），"
            f"head_bn={bool(args.head_bn)}")

    # ---------------- 训练 ----------------
    epochs = args.smoke_epochs if args.smoke_epochs else args.epochs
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

    for ep in range(start_epoch, epochs):
        t_ep = time.perf_counter()
        lr = cosine_lr(ep, epochs, args.lr) if args.schedule == "cosine" else \
            (args.lr * (0.5 ** sum(ep >= e for e in (15, 25))))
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

        do_eval = ((ep + 1) % args.eval_every == 0) or (ep + 1 == epochs)
        if do_eval:
            ev = evaluate(params, Xva, yva, batch_size=EVAL_BATCH, variant=args.variant,
                          indices=indices)
            score = ev["val_acc"] if args.monitor == "val_acc" else -ev["val_loss"]
            if score > best["score"]:
                best.update(score=score, epoch=ep + 1, val_acc=ev["val_acc"],
                            val_loss=ev["val_loss"])
                np.savez(best_path, **params)
            hist.append((ep + 1, ev["val_acc"], ev["val_loss"]))
            ev_txt = (f"| val_loss={ev['val_loss']:.4f} val_acc={ev['val_acc']:.4f} "
                      f"({'↑best' if best['epoch'] == ep + 1 else 'best@' + str(best['epoch'])})")
        else:
            ev_txt = "| (本轮不评估)"
        ep_sec = time.perf_counter() - t_ep
        curve.log(epoch=ep + 1, lr=lr, train_loss=f"{train_loss:.6f}", train_acc=f"{train_acc:.6f}",
                  val_loss=(f"{ev['val_loss']:.6f}" if do_eval else ""),
                  val_acc=(f"{ev['val_acc']:.6f}" if do_eval else ""),
                  val_err=(f"{ev['val_err']:.6f}" if do_eval else ""), n_train_seen=seen,
                  epoch_sec=f"{ep_sec:.2f}", cum_sec=f"{time.perf_counter() - t_start:.1f}",
                  peak_mem_mb=f"{C.peak_mem_mb():.0f}")
        last_epoch = ep + 1
        log.log(f"ep{ep + 1:3d} lr={lr:.2e} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"{ev_txt} ({ep_sec:.1f}s, peak {C.peak_mem_mb():.0f}MB)")

        # 每 epoch 末落盘完整状态
        save_state(run_dir, params, opt, rngs, ep + 1, best)

        if args.patience > 0 and do_eval and (ep + 1) >= args.min_epochs:
            no_better = (ep + 1) - best["epoch"]
            if no_better >= args.patience:
                stopped = ep + 1
                log.log(f"早停触发：已 {no_better} 个 epoch 未刷新 {args.monitor}"
                        f"（best@{best['epoch']}）")
                break

        if args.max_seconds > 0 and (time.perf_counter() - t_start) > args.max_seconds:
            stopped = "time-budget"
            log.log(f"时间预算到（{time.perf_counter() - t_start:.0f}s）：已保存 ep{ep + 1}"
                    f" 完整状态，优雅退出")
            break

    curve.close()

    if stopped == "time-budget":
        log.log(f"本段结束，进度 {last_epoch}/{epochs} epoch；下次用 --resume 继续")
        log.close()
        return

    # ---------------- 恢复最佳 ckpt → 最终评估 ----------------
    z = np.load(best_path)
    params = {k: z[k] for k in z.files}
    fin = evaluate(params, Xva, yva, batch_size=EVAL_BATCH, variant=args.variant,
                   indices=indices)
    from cnn import predict_batch
    yhat = predict_batch(params, Xva, batch_size=EVAL_BATCH, variant=args.variant,
                         indices=indices)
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
        exp_id=args.exp_id, route="03", scheme="C", variant=args.variant,
        level="L0", change_point="L0 方案落地（整体切换自 方案 A）",
        seed=args.seed, split_seed=C.SEED, split="48k/12k",
        n_train=len(Xtr), n_val=len(Xva),
        val_acc=fin["val_acc"], val_err_n=int(len(err_idx)), val_loss=fin["val_loss"],
        best_epoch=best["epoch"], epochs_run=last_epoch, epochs_planned=epochs,
        early_stopped=stopped, monitor=args.monitor, patience=args.patience,
        lr=args.lr, schedule=args.schedule, batch=args.batch, wd=args.wd,
        keep_p=args.keep_p, head_bn=bool(args.head_bn),
        aug=args.aug, aug_seed=args.aug_seed, elastic_sigma=args.elastic_sigma,
        elastic_alpha_simard=args.elastic_alpha_simard, elastic_alpha_std=alpha_std,
        deskew=bool(args.deskew), centering=bool(args.centering),
        params=n_params, running_stats=n_running,
        train_sec=time.perf_counter() - t_start, peak_mem_mb=C.peak_mem_mb(),
        mu=mu, sigma=sigma, preproc=pre.config(),
    )
    C.dump_json(os.path.join(run_dir, "run_summary.json"), meta)
    C.append_summary(os.path.join(HERE, "summary.csv"), dict(
        exp_id=args.exp_id, route="03", scheme="C", variant=args.variant, level="L0",
        change_point="L0 方案落地", seed=args.seed, split="48k/12k",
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
