"""Train the submitted Modern-LeNet on MNIST.

Pipeline: load raw MNIST -> stratified 80/20 split -> deskew/normalize (fit on
the train split only) -> optional affine augmentation -> mini-batch training
with early stopping -> save the best weights, the preprocessor and a summary.

Usage:
    python train.py --data <dir with train_images.npy/train_labels.npy>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import struct
import time

import numpy as np

from model_definition import (Preprocessor, build_indices, count_params, forward, backward,
                              init_params, init_opt_state, optimizer_step, predict_logits,
                              softmax_cross_entropy, step_lr,
                              CENTER, warp_affine)

SEED = 20241005        # one global seed: split, init, shuffling, dropout, augmentation
VAL_FRAC = 0.2         # 60k -> 48k train / 12k validation


# Affine augmentation ranges; every augmented copy draws its own values per sample.
SHIFT_PX = 2.0                  # translation bound in pixels (row and column)
ROT_DEG = 10.0                  # rotation bound in degrees
SCALE_LO, SCALE_HI = 0.9, 1.1   # isotropic zoom bound
SHEAR_RAD = 0.15                # horizontal shear bound in radians



# Data loading
def load_mnist(data_dir):
    data_dir = os.path.abspath(data_dir)
    npy = os.path.join(data_dir, "train_images.npy")
    if os.path.exists(npy):                     # fast path: already converted
        x = np.load(npy)
        y = np.load(os.path.join(data_dir, "train_labels.npy")).astype(np.int64)
        assert x.shape == (60000, 28, 28), f"unexpected training array shape {x.shape}"
        return x, y

    def _idx(name):
        path = os.path.join(data_dir, name)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as f:
            raw = f.read()
        magic, n = struct.unpack(">II", raw[:8])
        if magic == 2051:                                   # images: header holds N, H, W
            h, w = struct.unpack(">II", raw[8:16])
            return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, h, w)
        if magic == 2049:                                   # labels: header holds N only
            return np.frombuffer(raw[8:], dtype=np.uint8).astype(np.int64)
        raise ValueError(f"not an IDX file: {path}")

    for sub in (".", "raw"):
        try:
            x = _idx(os.path.join(sub, "train-images-idx3-ubyte.gz"))
            y = _idx(os.path.join(sub, "train-labels-idx1-ubyte.gz"))
            return x, y
        except (OSError, ValueError):
            continue
    raise FileNotFoundError(
        f"could not find MNIST training data under {data_dir}; expected train_images.npy "
        f"or the IDX .gz archives")


def stratified_split(labels, val_frac=VAL_FRAC, seed=SEED):
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))  # shuffled indices of class c
        n_val = int(round(len(idx) * val_frac))            # same fraction from every class
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(val_parts))



# Augmentation: one affine warp per copy, sampled once
def _affine_matrices(theta, s, sh):
    n = len(theta)
    cos, sin = np.cos(theta), np.sin(theta)
    R = np.empty((n, 2, 2), dtype=np.float64)
    R[:, 0, 0], R[:, 0, 1] = cos, -sin
    R[:, 1, 0], R[:, 1, 1] = sin, cos
    S = np.zeros((n, 2, 2), dtype=np.float64)
    S[:, 0, 0] = S[:, 1, 1] = s
    Sh = np.zeros((n, 2, 2), dtype=np.float64)
    Sh[:, 0, 0] = Sh[:, 1, 1] = 1.0
    Sh[:, 0, 1] = sh
    return Sh @ R @ S


def make_augmented(x01, seed, n_copies=2, chunk=8000):
    rng = np.random.default_rng(seed)
    n = len(x01)
    outs = [np.empty((n, 28, 28), dtype=np.float32) for _ in range(n_copies)]
    for s0 in range(0, n, chunk):          # chunked to bound peak memory
        e0 = min(s0 + chunk, n)
        xb = x01[s0:e0]
        m = e0 - s0
        for k in range(n_copies):          # one independent warp per copy
            dr = rng.uniform(-SHIFT_PX, SHIFT_PX, size=m)
            dc = rng.uniform(-SHIFT_PX, SHIFT_PX, size=m)
            theta = np.deg2rad(rng.uniform(-ROT_DEG, ROT_DEG, size=m))
            sc = rng.uniform(SCALE_LO, SCALE_HI, size=m)
            sh = rng.uniform(-SHEAR_RAD, SHEAR_RAD, size=m)
            A = _affine_matrices(theta, sc, sh)
            A_inv = np.linalg.inv(A)                    # sampling needs the inverse map
            c0 = np.array([CENTER, CENTER], dtype=np.float64)
            # Translation t places the destination relative to the image center.
            t = np.stack([CENTER + dr, CENTER + dc], axis=1) - (A @ c0)
            outs[k][s0:e0] = np.clip(warp_affine(xb, A_inv, t), 0.0, 1.0)
    # Quantize back to uint8 so augmented data follows the same pipeline as raw data.
    aug = np.rint(np.clip(np.concatenate(outs, axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
    return aug, np.tile(np.arange(n), n_copies)         # copy j of image i -> source i



def main():
    ap = argparse.ArgumentParser(description="Train the submitted Modern-LeNet on MNIST.")
    ap.add_argument("--data", required=True,
                    help="directory holding train_images.npy / train_labels.npy "
                         "(or the raw IDX .gz archives)")
    ap.add_argument("--out", default="runs/EXP-03-A-04-reproduce")
    # Model and optimization
    ap.add_argument("--variant", default="M", choices=["M", "S"])   # preset size M or S
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)                # weight decay (W matrices only)
    ap.add_argument("--keep-p", type=float, default=0.7, help="keep probability; dropout = 0.3")
    # Augmentation, reproducibility and stopping
    ap.add_argument("--aug", type=int, default=2, help="affine copies per training image")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--patience", type=int, default=5)               # 0 disables early stopping
    ap.add_argument("--eval-batch", type=int, default=1024)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.txt")
    t_start = time.perf_counter()

    def log(msg):
        """Print and append to log.txt in the run directory."""
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


    # --- Data: stratified split, then fit preprocessing on the train split only ---
    x, y = load_mnist(args.data)
    tr_idx, va_idx = stratified_split(y, VAL_FRAC, SEED)
    log(f"data: train {len(tr_idx)} / val {len(va_idx)} (split seed {SEED})")
    Xtr_u8, ytr = x[tr_idx], y[tr_idx]
    Xva_u8, yva = x[va_idx], y[va_idx]
    pre = Preprocessor(deskew=True, centering=False)
    mu, sigma = pre.fit(Xtr_u8)          # train-only stats: no leakage from val
    log(f"preprocessing fitted on {len(tr_idx)} training images: mu={mu:.6f} sigma={sigma:.6f}")
    # --- Augmentation: every warped copy inherits the label of its source image ---
    if args.aug > 0:
        x01 = Preprocessor._to01(Xtr_u8)
        aug_u8, src_idx = make_augmented(x01, seed=args.seed, n_copies=args.aug)
        Xtr_u8_all = np.concatenate([Xtr_u8, aug_u8], axis=0)
        ytr_all = np.concatenate([ytr, ytr[src_idx]], axis=0)
        del x01, aug_u8                      # release the temporary copies
        log(f"augmentation x{args.aug}: {len(Xtr_u8)} -> {len(Xtr_u8_all)} training samples")
    else:
        Xtr_u8_all, ytr_all = Xtr_u8, ytr

    Xtr = pre.transform(Xtr_u8_all)
    Xva = pre.transform(Xva_u8)
    log(f"preprocessed: Xtr {Xtr.shape}, Xva {Xva.shape}")
    # Independent RNG streams: parameter init, epoch shuffling, dropout masks.
    ss = np.random.SeedSequence(args.seed)
    rng_init, rng_shuffle, rng_drop = (np.random.default_rng(s) for s in ss.spawn(3))
    params = init_params(args.variant, rng=rng_init)
    indices = build_indices(args.variant)
    opt = init_opt_state(params)
    n_learn, n_running = count_params(params)
    log(f"model {args.variant}: {n_learn} learnable parameters (+ {n_running} BN statistics)")
    curve_path = os.path.join(args.out, "curves.csv")
    with open(curve_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)                    # one row of metrics per epoch
        w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_err",
                    "epoch_sec", "cum_sec"])

        best = {"score": -np.inf, "epoch": -1, "val_acc": 0.0, "val_loss": 0.0}
        best_path = os.path.join(args.out, "best_params.npz")
        n = len(Xtr)

        # --- Training epochs ---
        for ep in range(args.epochs):
            t_ep = time.perf_counter()
            lr = step_lr(ep, args.lr)             # step decay: 1x -> 0.5x -> 0.25x
            perm = rng_shuffle.permutation(n)     # reshuffle every epoch
            loss_sum, correct, seen = 0.0, 0, 0
            for s in range(0, n, args.batch):
                idx_b = perm[s:s + args.batch]
                Xb, yb = Xtr[idx_b], ytr_all[idx_b]
                logits, cache = forward(Xb, params, training=True, rng=rng_drop,
                                        keep_p=args.keep_p, indices=indices, variant=args.variant)
                loss, dlogits = softmax_cross_entropy(logits, yb)
                grads = backward(dlogits, cache, params)
                optimizer_step(params, grads, opt, lr, weight_decay=args.wd)
                m = len(idx_b)
                loss_sum += loss * m              # weight by batch size (last batch is smaller)
                correct += int(np.sum(logits.argmax(axis=1) == yb))
                seen += m
            train_loss, train_acc = loss_sum / seen, correct / seen

            # Validation: stable log-softmax cross-entropy (subtract the row max).
            lv = predict_logits(params, Xva, batch_size=args.eval_batch,
                                variant=args.variant, indices=indices)
            m = lv.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(lv - m).sum(axis=1, keepdims=True))
            val_loss = float(np.mean(lse.ravel() - lv[np.arange(len(yva)), yva]))
            val_acc = float(np.mean(lv.argmax(axis=1) == yva))

            w.writerow([ep + 1, f"{lr:g}", f"{train_loss:.6f}", f"{train_acc:.6f}",
                        f"{val_loss:.6f}", f"{val_acc:.6f}", f"{1.0 - val_acc:.6f}",
                        f"{time.perf_counter() - t_ep:.2f}", f"{time.perf_counter() - t_start:.1f}"])
            cf.flush()
            log(f"ep{ep + 1:3d} lr={lr:.2e} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            # Keep the checkpoint with the best validation accuracy so far.
            if val_acc > best["score"]:
                best.update(score=val_acc, epoch=ep + 1, val_acc=val_acc, val_loss=val_loss)
                np.savez(best_path, **params)

            # Stop once validation accuracy has not improved for `patience` epochs.
            if args.patience > 0 and (ep + 1) - best["epoch"] >= args.patience:
                log(f"early stop: no improvement for {args.patience} epochs (best@{best['epoch']})")
                break

    # --- Final evaluation with the best checkpoint ---
    with np.load(best_path, allow_pickle=False) as checkpoint:
        params = {key: checkpoint[key] for key in checkpoint.files}
    lv = predict_logits(params, Xva, batch_size=args.eval_batch,
                        variant=args.variant, indices=indices)
    yhat = lv.argmax(axis=1)
    val_acc = float(np.mean(yhat == yva))
    err = int(np.sum(yhat != yva))

    # --- Save artifacts: weights plus the fitted preprocessor ---
    model_dir = os.path.join(args.out, "model")
    os.makedirs(model_dir, exist_ok=True)
    np.savez(os.path.join(model_dir, "params.npz"), **params)
    pre.save(os.path.join(model_dir, "preproc.npz"))

    # Confusion matrix: rows = true class, columns = predicted class.
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (yva, yhat), 1)
    # Machine-readable record of the config and final metrics for this run.
    with open(os.path.join(args.out, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(exp_id="EXP-03-A-04", variant=args.variant, seed=args.seed,
                       split="48k/12k", split_seed=SEED, n_train=len(Xtr), n_val=len(Xva),
                       val_acc=val_acc, val_err_n=err, best_epoch=best["epoch"],
                       epochs=args.epochs, batch=args.batch, lr=args.lr, wd=args.wd,
                       dropout=1.0 - args.keep_p, aug=args.aug, schedule="step",
                       params=n_learn, running_stats=n_running, mu=mu, sigma=sigma,
                       train_sec=time.perf_counter() - t_start,
                       confusion_matrix=cm.tolist()), f, indent=2)

    log(f"done: best@{best['epoch']} val_acc={val_acc:.6f} errors {err}/{len(yva)}")
    log(f"saved model to {model_dir}")


if __name__ == "__main__":
    main()
