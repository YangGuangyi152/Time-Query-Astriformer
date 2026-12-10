from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

CHEMICALS = [
    "GC",
    "GA",
    "EGC",
    "PB1",
    "C",
    "CA",
    "EGCG",
    "EC",
    "PB2",
    "VL",
    "ECG",
    "FA",
    "p_CA",
    "Q",
    "KF",
]


@dataclass
class CurveData:
    chemistry: np.ndarray
    assessor: np.ndarray
    wine: np.ndarray
    curves: np.ndarray
    times: np.ndarray
    curve_ids: np.ndarray
    assessor_names: list[str]
    chemical_names: list[str]


class TrainOnlyStandardizer:

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.fitted_wines_: tuple[int, ...] = ()

    def fit(self, x: np.ndarray, wine_ids: np.ndarray) -> "TrainOnlyStandardizer":
        _, first = np.unique(wine_ids, return_index=True)
        x_wine = x[np.sort(first)]
        self.mean_ = x_wine.mean(axis=0)
        scale = x_wine.std(axis=0, ddof=0)
        self.scale_ = np.where(scale < 1e-12, 1.0, scale)
        self.fitted_wines_ = tuple(sorted((int(v) for v in np.unique(wine_ids))))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer must be fitted before transform().")
        return ((x - self.mean_) / self.scale_).astype(np.float32)


def _parse_time(column: str) -> float:
    return float(column.removeprefix("t_").removesuffix("s"))


def load_curve_data(processed_dir: str | Path) -> CurveData:
    processed_dir = Path(processed_dir)
    meta = pd.read_csv(processed_dir / "modeling_table_curve_level.csv")
    wide = pd.read_csv(processed_dir / "ti_curves_wide.csv")
    time_cols = [c for c in wide.columns if c.startswith("t_")]
    merged = meta[["curve_id", "wine_id", "assessor_id", *CHEMICALS]].merge(
        wide[["curve_id", *time_cols]], on="curve_id", how="inner", validate="one_to_one"
    )
    if len(merged) != 759 or merged["wine_id"].nunique() != 56:
        raise ValueError(
            f"Expected 759 curves from 56 wines, got {len(merged)} and {merged['wine_id'].nunique()}."
        )
    if merged[time_cols].isna().any().any():
        raise ValueError("Curve matrix contains missing values.")
    assessors = sorted(merged["assessor_id"].unique())
    assessor_map = {name: i for i, name in enumerate(assessors)}
    times = np.asarray([_parse_time(c) for c in time_cols], dtype=np.float32)
    return CurveData(
        chemistry=merged[CHEMICALS].to_numpy(np.float32),
        assessor=merged["assessor_id"].map(assessor_map).to_numpy(np.int64),
        wine=merged["wine_id"].to_numpy(np.int64),
        curves=merged[time_cols].to_numpy(np.float32),
        times=times,
        curve_ids=merged["curve_id"].to_numpy(),
        assessor_names=assessors,
        chemical_names=CHEMICALS.copy(),
    )


def nested_indices(
    data: CurveData, processed_dir: str | Path, outer_fold: int, inner_fold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = pd.read_csv(Path(processed_dir) / "nested_wine_folds.csv")
    selected = split[split["outer_fold"] == outer_fold]
    test_wines = selected.loc[selected["outer_role"] == "test", "wine_id"].to_numpy()
    dev = selected[selected["outer_role"] == "train"]
    val_wines = dev.loc[dev["inner_validation_fold"] == inner_fold, "wine_id"].to_numpy()
    train_wines = dev.loc[dev["inner_validation_fold"] != inner_fold, "wine_id"].to_numpy()
    return (
        np.flatnonzero(np.isin(data.wine, train_wines)),
        np.flatnonzero(np.isin(data.wine, val_wines)),
        np.flatnonzero(np.isin(data.wine, test_wines)),
    )


class CurveDataset(Dataset):

    def __init__(
        self,
        data: CurveData,
        indices: np.ndarray,
        scaler: TrainOnlyStandardizer,
        assessor_baseline=None,
    ):
        self.indices = np.asarray(indices)
        self.x = torch.from_numpy(scaler.transform(data.chemistry[self.indices]))
        self.assessor = torch.from_numpy(data.assessor[self.indices])
        target = data.curves[self.indices] / 10.0
        if assessor_baseline is not None:
            target = target - assessor_baseline[data.assessor[self.indices]]
        self.y = torch.from_numpy(target.astype(np.float32))
        self.wine = torch.from_numpy(data.wine[self.indices])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        return (self.x[item], self.assessor[item], self.y[item], self.wine[item])


def wine_balanced_sampler(wines: np.ndarray, seed: int) -> WeightedRandomSampler:
    wines = np.asarray(wines)
    unique, counts = np.unique(wines, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    weights = np.asarray([1.0 / count_map[int(w)] for w in wines], dtype=np.float64)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.from_numpy(weights), num_samples=len(wines), replacement=True, generator=generator
    )
