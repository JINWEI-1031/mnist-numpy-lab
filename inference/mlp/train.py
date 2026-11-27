import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from model_definition import adam_step, backward, cross_entropy, forward, initialize, pixels


SEED = 20241005
BATCH_SIZE = 128
L2 = 1e-4


def split_indices(labels, rng):
    train, validation = [], []
    for digit in range(10):
        indices = rng.permutation(np.flatnonzero(labels == digit))
        count = round(0.2 * len(indices))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    return np.array(sorted(train)), np.array(sorted(validation))


def evaluate(x, y, params):
    loss_sum = 0.0
    correct = 0
    for start in range(0, len(y), 2048):
        labels = y[start:start + 2048]
        scores, _ = forward(x[start:start + 2048], params)
        loss, _ = cross_entropy(scores, labels)
        loss_sum += float(loss) * len(labels)
        correct += np.count_nonzero(scores.argmax(axis=1) == labels)
    return loss_sum / len(y), correct / len(y)


def train(data_dir, out, epochs):
    start_time = time.perf_counter()
    rng = np.random.default_rng(SEED)
    images = np.load(data_dir / "train_images.npy")
    labels = np.load(data_dir / "train_labels.npy")
    train_idx, val_idx = split_indices(labels, rng)
    x_train = pixels(images[train_idx])
    x_val = pixels(images[val_idx])
    y_train, y_val = labels[train_idx], labels[val_idx]
    mean = x_train.mean(dtype=np.float64)
    std = x_train.std(dtype=np.float64)
    x_train -= np.float32(mean)
    x_train /= np.float32(std)
    x_val -= np.float32(mean)
    x_val /= np.float32(std)

    params = initialize(rng)
    first = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    step = 0
    best_loss = math.inf
    best_epoch = 0
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Train: {len(y_train)} | Validation: {len(y_val)}", flush=True)

    with (out / "curves.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, epochs + 1):
            progress = (epoch - 1) / max(epochs - 1, 1)
            lr = 1e-5 + (1e-3 - 1e-5) * (1 + math.cos(math.pi * progress)) / 2
            order = rng.permutation(len(y_train))
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                scores, cache = forward(x_train[batch], params, rng)
                loss, gradient = cross_entropy(scores, y_train[batch])
                if not np.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
                grads = backward(gradient, cache, params, L2)
                step += 1
                adam_step(params, grads, first, second, step, lr)

            train_loss, train_acc = evaluate(x_train, y_train, params)
            val_loss, val_acc = evaluate(x_val, y_val, params)
            if not np.isfinite([train_loss, val_loss]).all():
                raise FloatingPointError(f"Non-finite evaluation loss in epoch {epoch}")
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])
            file.flush()
            print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} | "
                  f"val loss {val_loss:.4f} | val accuracy {val_acc:.2%}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, best_acc = val_loss, epoch, val_acc
                np.savez_compressed(model_dir / "params.npz", **params)
            if epoch - best_epoch >= 8:
                break

    np.savez(model_dir / "preproc.npz", mean=np.float32(mean), std=np.float32(std))
    elapsed = time.perf_counter() - start_time
    print(f"Saved epoch {best_epoch} | val loss {best_loss:.6f} | "
          f"val accuracy {best_acc:.6f} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a NumPy MLP on MNIST.")
    parser.add_argument("--data", type=Path, required=True, help="Directory with MNIST .npy files")
    parser.add_argument("--out", type=Path, required=True, help="Directory for model and loss curves")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    train(args.data, args.out, args.epochs)
