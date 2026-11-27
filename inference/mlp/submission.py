import csv
from pathlib import Path

import numpy as np
from PIL import Image

from model_definition import forward, pixels


def load_model(model_dir):
    model_dir = Path(model_dir)
    with np.load(model_dir / "params.npz") as saved:
        params = dict(saved)
    with np.load(model_dir / "preproc.npz") as saved:
        mean, std = saved["mean"].item(), saved["std"].item()
    return params, np.float32(mean), np.float32(std)


def predict(model, image_dir, output_csv):
    params, mean, std = model
    files = sorted(path for path in Path(image_dir).iterdir()
                   if path.is_file() and path.suffix.lower() == ".png")
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "predicted_label"])
        for start in range(0, len(files), 256):
            batch = files[start:start + 256]
            images = []
            for path in batch:
                with Image.open(path) as image:
                    image = image.convert("L")
                    if image.size != (28, 28):
                        raise ValueError(f"Expected a 28 x 28 image: {path.name}")
                    images.append(np.array(image))
            x = (pixels(np.stack(images)) - mean) / std
            scores, _ = forward(x, params)
            writer.writerows((path.name, int(label))
                             for path, label in zip(batch, scores.argmax(axis=1)))
