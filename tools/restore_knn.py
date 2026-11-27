"""Reassemble the byte-exact kNN model archive shipped in Git-sized parts."""
import hashlib
import json
import os
from pathlib import Path


def restore(directory):
    directory = Path(directory)
    spec = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    target = directory.parent / spec["target"]
    if target.exists():
        with target.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest == spec["sha256"]:
            print("Already verified:", target)
            return target
    temp = target.with_suffix(".assembling")
    total = hashlib.sha256()
    with temp.open("wb") as output:
        for part in spec["parts"]:
            data = (directory / part["file"]).read_bytes()
            if len(data) != part["bytes"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
                raise ValueError("Invalid model part: " + part["file"])
            total.update(data)
            output.write(data)
    if temp.stat().st_size != spec["bytes"] or total.hexdigest() != spec["sha256"]:
        raise ValueError("Assembled model checksum mismatch")
    os.replace(temp, target)
    print("Restored and verified:", target)
    return target


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    restore(root / "experiments/01_classical_ml/方案A_增强kNN/model/knn_protos.npz.parts")
