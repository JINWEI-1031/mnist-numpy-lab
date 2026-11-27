"""Inference interface for the submitted MNIST model.

The teaching team imports `load_model` and `predict`:

    from submission import load_model, predict
    model = load_model("submissions/student_id/model")
    predict(model, "private_test/images", "results/predictions_student_id.csv")

Only the delivered artefacts are needed at inference: `model/params.npz` holds the
weights plus the batch-norm running statistics, `model/preproc.npz` holds the
preprocessing parameters fitted on the training split.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from model_definition import (PRESETS, Preprocessor, build_indices, forward, read_png)

VARIANT = "M"        # network preset matching the saved weights (Modern-LeNet "M")
BATCH = 256          # images per forward pass; bounds peak memory during inference


class DigitClassifier:
    def __init__(self, params, pre, indices, variant=VARIANT):
        self.params = params          # dict of NumPy tensors loaded from params.npz
        self.pre = pre                # fitted Preprocessor (deskew + standardisation)
        self.indices = indices        # cached im2col index buffers for this variant
        self.variant = variant

    @property
    def config(self):
        return dict(variant=self.variant, keep_p=PRESETS[self.variant]["keep_p"],
                    preproc=self.pre.config())

    def predict_array(self, X):
        out = np.empty(len(X), dtype=np.int64)
        for s in range(0, len(X), BATCH):
            # training=False: dropout is off and batch norm uses its running statistics.
            logits, _ = forward(X[s:s + BATCH], self.params, training=False,
                                indices=self.indices, variant=self.variant)
            out[s:s + BATCH] = logits.argmax(axis=1)
        return out

    def predict_uint8(self, imgs_u8):
        return self.predict_array(self.pre.transform(imgs_u8))


def load_model(model_dir):
    model_dir = Path(model_dir)
    params_path = model_dir / "params.npz"
    preproc_path = model_dir / "preproc.npz"
    if not params_path.exists():          # fail loudly rather than predict with nothing
        raise FileNotFoundError(f"model weights not found: {params_path}")
    if not preproc_path.exists():
        raise FileNotFoundError(f"preprocessing parameters not found: {preproc_path}")

    # allow_pickle=False: the archive is pure numeric arrays, so no code is executed.
    with np.load(params_path, allow_pickle=False) as archive:
        params = {key: archive[key] for key in archive.files}
    pre = Preprocessor.load(preproc_path)
    return DigitClassifier(params, pre, build_indices(VARIANT), VARIANT)


def predict(model, image_dir, output_csv):
    image_dir = Path(image_dir)
    # Sorted by name, so the output row order is deterministic.
    files = sorted(p for p in image_dir.iterdir()
                   if p.is_file() and p.suffix.lower() == ".png")
    if not files:
        raise FileNotFoundError(f"no PNG files found in {image_dir}")

    preds = np.empty(len(files), dtype=np.int64)
    for s in range(0, len(files), BATCH):
        chunk = files[s:s + BATCH]
        imgs = np.stack([read_png(str(p)) for p in chunk])          # (n,28,28) uint8
        preds[s:s + BATCH] = model.predict_uint8(imgs)

    output_csv = Path(output_csv)
    if output_csv.parent and str(output_csv.parent):
        os.makedirs(output_csv.parent, exist_ok=True)   # create the results directory if needed
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "predicted_label"])    # exactly the two required columns
        for path, label in zip(files, preds):
            writer.writerow([path.name, int(label)])
    return str(output_csv)
