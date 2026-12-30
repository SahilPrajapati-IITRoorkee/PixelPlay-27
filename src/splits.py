import json
from pathlib import Path

import numpy as np

from metrics import find_data_dir

SEED = 42
VAL_FRACTION = 0.10


def get_splits(data_dir=None, save_json=True):
    """Return (train_paths, val_paths) using the starter notebook's exact seed-42 90/10 split."""
    root = Path(data_dir) if data_dir is not None else find_data_dir()
    stage2_dir = root / "train" / "stage2"
    stage1_dir = root / "train" / "stage1"

    input_paths = sorted(stage2_dir.glob("*.png"))
    target_names = {path.name for path in stage1_dir.glob("*.png")}
    if len(input_paths) < 2 or {path.name for path in input_paths} != target_names:
        raise ValueError(f"Check the paired training folders in {root}")

    indices = np.random.default_rng(SEED).permutation(len(input_paths))
    val_count = max(1, round(VAL_FRACTION * len(indices)))
    val_paths = [input_paths[i] for i in indices[:val_count]]
    train_paths = [input_paths[i] for i in indices[val_count:]]

    if save_json:
        split_data = {
            "seed": SEED,
            "val_fraction": VAL_FRACTION,
            "train_ids": [p.stem for p in train_paths],
            "val_ids": [p.stem for p in val_paths],
        }
        Path("split.json").write_text(json.dumps(split_data, indent=2), encoding="utf-8")

    return train_paths, val_paths
