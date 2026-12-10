from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class CurveDataE:
    chemistry: np.ndarray
    assessor: np.ndarray
    wine: np.ndarray
    curves: np.ndarray
    times: np.ndarray
    curve_ids: np.ndarray
    assessor_names: list[str]
    chemical_names: list[str]


def load_frozen_dataset(path: str | Path) -> CurveDataE:
    z = np.load(path, allow_pickle=True)
    data = CurveDataE(
        chemistry=z["chemistry_curve_level"].astype(np.float32),
        assessor=z["assessor"].astype(np.int64),
        wine=z["wine"].astype(np.int64),
        curves=z["curves"].astype(np.float32),
        times=z["times"].astype(np.float32),
        curve_ids=z["curve_ids"].astype(str),
        assessor_names=z["assessor_names"].astype(str).tolist(),
        chemical_names=z["chemical_names"].astype(str).tolist(),
    )
    if data.curves.shape != (759, 150):
        raise ValueError(f"Unexpected curve shape: {data.curves.shape}")
    if len(np.unique(data.wine)) != 56 or len(data.assessor_names) != 18:
        raise ValueError("Frozen dataset dimensions do not match the audited dataset.")
    return data


def indices_for_wines(data: CurveDataE, wines) -> np.ndarray:
    return np.flatnonzero(np.isin(data.wine, np.asarray(wines, dtype=int)))
