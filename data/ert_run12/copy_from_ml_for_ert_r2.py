"""Copy the Run 12 files of the DNN_Tuned surrogate into data/ert_run12/ (this folder).

AI GENERATED FILE. This is the only place in the repo that names the external ML_for_ERT_R2 files.
It was run once, from a snapshot of them taken on 2026-12-11 (the working tree of ML_for_ERT_R2 plus
DNN_Tuned_predictions.npy from `git show` on branch Claude-Assisted-Mixup-PCA-and-model-fixes).

Usage, from the repo root, with SOURCE_DIR a folder holding the files named in COPIED_AS_IS and the two .npy arrays:
    python data/ert_run12/copy_from_ml_for_ert_r2.py SOURCE_DIR

The two big test arrays are re-saved losslessly as compressed .npz files (GitHub would not take 531 MB),
and the script asserts that every value and the dtype are unchanged. It then prints the sha256 of each file.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

TARGET_DIR = Path(__file__).resolve().parent
COPIED_AS_IS = ["normalization_params.npz", "20261203_182738_DNN_Tuned.keras", "box_parameters.csv",
                "mesh_positions.npy", "DNN_Tuned_predictions.npy"]
RESAVED = {"x_test_normalized_gridded": "x_test", "Y_test_normalized_gridded": "Y_test"}   # file stem -> npz key


def sha256(path):
    """AI GENERATED FUNCTION - The sha256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(source_dir):
    """AI GENERATED FUNCTION - Copy the files from source_dir into this folder and print their sha256."""
    source_dir = Path(source_dir)
    for name in COPIED_AS_IS:
        shutil.copyfile(source_dir / name, TARGET_DIR / name)
    for stem, key in RESAVED.items():
        original = np.load(source_dir / f"{stem}.npy")
        np.savez_compressed(TARGET_DIR / f"{stem}.npz", **{key: original})
        copy = np.load(TARGET_DIR / f"{stem}.npz")[key]
        assert copy.dtype == original.dtype and np.array_equal(copy, original, equal_nan=True), stem
    for name in COPIED_AS_IS + [f"{stem}.npz" for stem in RESAVED]:
        print(f"{sha256(TARGET_DIR / name)}  {name}")


if __name__ == "__main__":
    main(sys.argv[1])
