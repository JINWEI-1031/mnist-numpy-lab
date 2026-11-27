"""Check archived project artifacts without retraining or using the test set."""
import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-validation", action="store_true", help="Also evaluate both independent packages on their full validation splits")
    args = parser.parse_args()
    report = {"date": time.strftime("%Y-%m-%d"), "python": sys.version.split()[0], "numpy": np.__version__, "checks": []}

    def record(name, **details):
        report["checks"].append(dict(name=name, passed=True, **details))
        print("PASS", name, details, flush=True)

    python_files = sorted(p for p in ROOT.rglob("*.py") if ".git" not in p.parts)
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    record("python_syntax", files=len(python_files))

    entries = sorted((ROOT / "experiments").glob("*/*/train.py"))
    entries += sorted((ROOT / "inference").glob("*/train.py"))
    entries += [ROOT / "tools/predict.py", ROOT / "data/mnist/fetch_mnist.py"]
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for path in entries:
        result = subprocess.run([sys.executable, str(path), "--help"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=environment, timeout=30)
        if result.returncode:
            raise RuntimeError(str(path.relative_to(ROOT)) + "\n" + result.stderr)
    record("cli_help", entries=len(entries))

    count = 0
    for path in ROOT.rglob("*.json"):
        if ".git" not in path.parts:
            json.loads(path.read_text(encoding="utf-8-sig"))
            count += 1
    record("json_parse", files=count)

    numeric_archives = 0
    for path in (ROOT / "experiments").rglob("*.npz"):
        if path.name == "knn_protos.npz":
            continue
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                array = archive[key]
                if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                    raise ValueError("Non-finite array: " + str(path.relative_to(ROOT)) + ":" + key)
        numeric_archives += 1
    record("numeric_archives", files=numeric_archives)

    from restore_knn import restore
    archive = restore(ROOT / "experiments/01_classical_ml/方案A_增强kNN/model/knn_protos.npz.parts")
    record("knn_byte_exact_reassembly", bytes=archive.stat().st_size)

    splits = list((ROOT / "experiments").glob("*/*/split_idx.npz"))
    with np.load(splits[0]) as saved:
        train, validation = saved["train_idx"], saved["val_idx"]
    assert len(train) == 48000 and len(validation) == 12000
    assert len(np.intersect1d(train, validation)) == 0
    assert np.array_equal(np.sort(np.concatenate([train, validation])), np.arange(60000))
    for path in splits[1:]:
        with np.load(path) as saved:
            assert np.array_equal(saved["train_idx"], train), path
            assert np.array_equal(saved["val_idx"], validation), path
    record("research_split_consistency", files=len(splits), train=48000, validation=12000)

    data_dir = ROOT / "data/mnist/npy"
    if (data_dir / "train_images.npy").exists():
        images = np.load(data_dir / "train_images.npy", mmap_mode="r")
        labels = np.load(data_dir / "train_labels.npy", mmap_mode="r")
        with np.load(ROOT / "experiments/04_ensemble_tree/方案A_CNN投票集成/runs/EXP-04-A-01/member_preds.npz") as saved:
            truth = dict(saved)
        errors = np.flatnonzero(truth["p_A"] != truth["y_true"])
        chosen = np.unique(np.concatenate([np.arange(12), errors[:12]]))
        sample = images[validation[chosen]]

        directory = ROOT / "experiments/04_ensemble_tree/方案A_CNN投票集成"
        sys.path.insert(0, str(directory))
        E = importlib.import_module("ensemble")
        members = [E.Member(spec) for spec in E.MEMBERS]
        for member in members:
            predicted = member.predict(sample, chunk=24)
            assert np.array_equal(predicted, truth["p_" + member.tag][chosen]), member.tag
        ensemble = E.CnnVotingEnsemble(members, use_tta=True)
        assert np.array_equal(ensemble.predict(sample), truth["ens_tta"][chosen])
        record("five_cnn_members_and_tta_voting", images=len(sample), matches_archived_predictions=True)

        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            png = temp / "images"
            png.mkdir()
            for i, image in enumerate(sample[:12]):
                Image.fromarray(image).save(png / f"image_{i:05d}.png")
            for model in ["cnn", "mlp"]:
                output = temp / (model + ".csv")
                result = subprocess.run([sys.executable, str(ROOT / "tools/predict.py"), "--model", model, "--images", str(png), "--output", str(output)], capture_output=True, text=True, encoding="utf-8", env=environment, timeout=60)
                if result.returncode:
                    raise RuntimeError(result.stderr)
                with output.open(encoding="utf-8") as file:
                    reader = csv.DictReader(file)
                    assert reader.fieldnames == ["filename", "predicted_label"]
                    rows = list(reader)
                assert len(rows) == 12
                assert [row["filename"] for row in rows] == sorted(p.name for p in png.iterdir())
                assert all(0 <= int(row["predicted_label"]) <= 9 for row in rows)
                record(model + "_png_csv_interface", images=len(rows))

        if args.full_validation:
            sys.path.insert(0, str(ROOT / "inference/cnn"))
            for name in ["submission", "model_definition"]:
                sys.modules.pop(name, None)
            cnn = importlib.import_module("submission")
            model = cnn.load_model(ROOT / "inference/cnn/model")
            predicted = model.predict_uint8(images[validation])
            error_count = int(np.count_nonzero(predicted != labels[validation]))
            assert error_count == 56, error_count
            record("cnn_full_validation", images=12000, errors=error_count, accuracy=1 - error_count / 12000)

            sys.path.insert(0, str(ROOT / "inference/mlp"))
            for name in ["submission", "model_definition", "train"]:
                sys.modules.pop(name, None)
            mlp = importlib.import_module("submission")
            trainer = importlib.import_module("train")
            _, mlp_validation = trainer.split_indices(labels, np.random.default_rng(trainer.SEED))
            params, mean, std = mlp.load_model(ROOT / "inference/mlp/model")
            x = (mlp.pixels(images[mlp_validation]) - mean) / std
            logits, _ = mlp.forward(x, params)
            error_count = int(np.count_nonzero(logits.argmax(axis=1) != labels[mlp_validation]))
            assert error_count == 182, error_count
            record("mlp_full_validation", images=len(mlp_validation), errors=error_count, accuracy=1 - error_count / len(mlp_validation))
    else:
        report["skipped"] = ["Data-dependent checks: run data/mnist/fetch_mnist.py first"]

    report["retrained"] = False
    report["public_test_evaluated"] = False
    (ROOT / "results/verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved results/verification.json", flush=True)


if __name__ == "__main__":
    main()
