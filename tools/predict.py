"""Predict a directory of PNG digits with a saved CNN or MLP."""
import argparse
import importlib
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1] / "inference" / args.model
    sys.path.insert(0, str(directory))
    module = importlib.import_module("submission")
    module.predict(module.load_model(directory / "model"), args.images, args.output)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
