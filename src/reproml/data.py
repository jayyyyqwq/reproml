"""The `prepare` stage: a deterministic stratified split, written as CSV (target last)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

Array = NDArray[np.float64]


def prepare(out_dir: Path, test_size: float, seed: int) -> tuple[int, int]:
    """Write train.csv and test.csv under out_dir; returns the two row counts."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5")
    bunch = load_breast_cancer()
    table = np.column_stack([bunch.data, bunch.target])
    train, test = train_test_split(
        table, test_size=test_size, random_state=seed, stratify=bunch.target
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ",".join([*bunch.feature_names, "target"])
    for name, part in (("train", train), ("test", test)):
        np.savetxt(
            out_dir / f"{name}.csv", part, delimiter=",", header=header, comments="", fmt="%.10g"
        )
    return len(train), len(test)


def load_xy(path: Path) -> tuple[Array, Array]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `reproml prepare` first")
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    return table[:, :-1], table[:, -1].astype(int)
