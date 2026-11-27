"""Fetch official MNIST IDX archives, verify hashes, and decode NumPy arrays."""
import argparse
import csv
import gzip
import hashlib
import json
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

FILES = {
    "train-images-idx3-ubyte.gz": (9912422, "f68b3c2dcbeaaa9fbdd348bbdeb94873", "train_images.npy", (60000, 28, 28)),
    "train-labels-idx1-ubyte.gz": (28881, "d53e105ee54ea40749a09fcbcd1e9432", "train_labels.npy", (60000,)),
    "t10k-images-idx3-ubyte.gz": (1648877, "9fb629c4189551a2d022fa330f9573f3", "test_images.npy", (10000, 28, 28)),
    "t10k-labels-idx1-ubyte.gz": (4542, "ec29112dd5afa0611ce80d1b7f02629c", "test_labels.npy", (10000,)),
}
MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]


def valid(data, size, digest):
    return len(data) == size and hashlib.md5(data).hexdigest() == digest


def decode(data, shape):
    raw = gzip.decompress(data)
    dimensions = len(shape)
    header_size = 4 * (dimensions + 1)
    header = struct.unpack(">" + "I" * (dimensions + 1), raw[:header_size])
    if header[0] != (2051 if dimensions == 3 else 2049) or header[1:] != shape:
        raise ValueError("Unexpected IDX header")
    return np.frombuffer(raw[header_size:], dtype=np.uint8).reshape(shape).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw_dir, npy_dir = root / "raw", root / "npy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    npy_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (size, digest, output, shape) in FILES.items():
        path = raw_dir / name
        data = path.read_bytes() if path.exists() else b""
        if not valid(data, size, digest):
            errors = []
            for mirror in MIRRORS:
                try:
                    with urllib.request.urlopen(mirror + name, timeout=30) as response:
                        data = response.read()
                    if not valid(data, size, digest):
                        raise ValueError("Archive checksum mismatch")
                    path.write_bytes(data)
                    break
                except (OSError, ValueError, urllib.error.URLError) as exc:
                    errors.append(str(exc))
            else:
                raise RuntimeError("Download failed for " + name + ": " + "; ".join(errors))
        array = decode(data, shape)
        if len(shape) == 1 and not np.isin(array, np.arange(10)).all():
            raise ValueError("Invalid digit labels")
        np.save(npy_dir / output, array)
        manifest.append(dict(file=name, bytes=size, md5=digest, array=output, shape=shape))
        print("Verified:", output, array.shape)
    if not args.no_png:
        from PIL import Image
        png = root / "png/test"
        png.mkdir(parents=True, exist_ok=True)
        images = np.load(npy_dir / "test_images.npy")
        labels = np.load(npy_dir / "test_labels.npy")
        with (png.parent / "labels.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["filename", "true_label"])
            for index, (image, label) in enumerate(zip(images, labels)):
                name = f"image_{index:05d}.png"
                Image.fromarray(image).save(png / name)
                writer.writerow([name, int(label)])
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
