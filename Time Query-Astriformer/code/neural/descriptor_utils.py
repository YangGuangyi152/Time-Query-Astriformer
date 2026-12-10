from __future__ import annotations
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ModelType = Literal["transformer", "xgboost"]
IdMode = Literal["embedding", "onehot", "none"]
SplitType = Literal["random", "group_by_wine"]


@dataclass(frozen=True)
class Config:
    run_name: str = "abl"
    out_dir: str = "outputs"
    results_csv: str = "results.csv"
    data_path: str = "data.xlsx"
    panelist_col: int = 0
    wine_col: int = 1
    numeric_range: Tuple[str, str] = ("GC", "KF")
    target_slice: Tuple[int, int] = (2, 8)
    model_type: ModelType = "transformer"
    id_mode: IdMode = "embedding"
    use_unk: bool = False
    scale_x: bool = True
    scale_y: bool = True
    split_type: SplitType = "random"
    val_ratio: float = 0.25
    seed: int = 3407
    epochs: int = 800
    batch_size: int = 64
    lr: float = 0.001
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    device: str = "auto"
    warmup_epochs: int = 50
    num_cycles: float = 0.5
    d_model: int = 32
    depth: int = 6
    heads: int = 8
    dim_head: int = 16
    attn_dropout: float = 0.1
    ff_dropout: float = 0.1
    num_special_tokens: int = 2
    num_residual_streams: int = 4
    xgb_n_estimators: int = 800
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 6
    xgb_subsample: float = 0.9
    xgb_colsample_bytree: float = 0.9
    xgb_reg_lambda: float = 1.0


@dataclass
class PreprocessArtifacts:
    panelist_mapping: Dict[str, int]
    x_scaler: Optional[StandardScaler]
    y_scaler: Optional[MinMaxScaler]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_results_csv(path: str, row: Dict[str, Any]) -> None:
    df = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _read_table(path: str) -> pd.DataFrame:
    suf = os.path.splitext(path)[1].lower()
    if suf in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if suf == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported data file suffix: {suf}")


def build_panelist_mapping(panelist_ids: Sequence[Any]) -> Dict[str, int]:
    tokens = pd.Series(panelist_ids).astype(str)
    uniq = sorted(tokens.unique().tolist())
    return {u: i for i, u in enumerate(uniq)}


def encode_panelist(
    ids: Sequence[Any], mapping: Dict[str, int], use_unk: bool = False
) -> np.ndarray:
    tokens = pd.Series(ids).astype(str).to_list()
    P = len(mapping)
    unk = P
    out = np.empty(len(tokens), dtype=np.int64)
    for i, t in enumerate(tokens):
        if t in mapping:
            out[i] = mapping[t]
        elif use_unk:
            out[i] = unk
        else:
            raise KeyError(f"Unknown panelist_id={t} but use_unk=False")
    return out


def onehot_from_int(x: np.ndarray, num_classes: int) -> np.ndarray:
    x = x.reshape(-1).astype(np.int64, copy=False)
    oh = np.zeros((x.shape[0], num_classes), dtype=np.float32)
    valid = (x >= 0) & (x < num_classes)
    oh[np.arange(x.shape[0])[valid], x[valid]] = 1.0
    return oh


def preprocess_data(
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PreprocessArtifacts]:
    df = _read_table(cfg.data_path)
    panelist = df.iloc[:, cfg.panelist_col].astype(str)
    wine = df.iloc[:, cfg.wine_col].astype(str)
    start, end = cfg.numeric_range
    if start not in df.columns or end not in df.columns:
        raise KeyError(f"numeric_range {cfg.numeric_range} not found in columns")
    X_num = df.loc[:, start:end].to_numpy(dtype=np.float32)
    X_num = np.nan_to_num(X_num, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    a, b = cfg.target_slice
    y = df.iloc[:, a:b].to_numpy(dtype=np.float32)
    if y.shape[1] != 6:
        raise ValueError(f"target_slice {cfg.target_slice} expected 6 cols, got {y.shape[1]}")
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    x_scaler: Optional[StandardScaler] = None
    if cfg.scale_x:
        x_scaler = StandardScaler()
        X_num = x_scaler.fit_transform(X_num).astype(np.float32, copy=False)
    y_scaler: Optional[MinMaxScaler] = None
    if cfg.scale_y:
        y_scaler = MinMaxScaler()
        y = y_scaler.fit_transform(y).astype(np.float32, copy=False)
    mapping = build_panelist_mapping(panelist)
    X_id_int = encode_panelist(panelist, mapping, use_unk=cfg.use_unk).astype(np.int64, copy=False)
    groups, _ = pd.factorize(wine, sort=True)
    groups = groups.astype(np.int64, copy=False)
    return (X_num, X_id_int, y, groups, PreprocessArtifacts(mapping, x_scaler, y_scaler))


def make_split(
    cfg: Config, n: int, y: np.ndarray, groups: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    if cfg.split_type == "random":
        tr, va = train_test_split(idx, test_size=cfg.val_ratio, shuffle=True, random_state=cfg.seed)
        return (tr, va)
    if cfg.split_type == "group_by_wine":
        gss = GroupShuffleSplit(n_splits=1, test_size=cfg.val_ratio, random_state=cfg.seed)
        tr, va = next(gss.split(idx, y, groups=groups))
        return (tr, va)
    raise ValueError(f"Unknown split_type={cfg.split_type}")


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.shape != y_pred.shape or y_true.shape[1] != 6:
        raise ValueError(f"Expected [N,6], got true={y_true.shape}, pred={y_pred.shape}")
    out: Dict[str, float] = {}
    r2s: List[float] = []
    maes: List[float] = []
    for i in range(6):
        r2 = float(r2_score(y_true[:, i], y_pred[:, i]))
        mae = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
        out[f"r2_{i}"] = r2
        out[f"mae_{i}"] = mae
        r2s.append(r2)
        maes.append(mae)
    out["r2_macro"] = float(np.mean(r2s))
    out["mae_macro"] = float(np.mean(maes))
    return out


def count_params_torch(model: Any) -> int:
    try:
        return int(sum((p.numel() for p in model.parameters() if p.requires_grad)))
    except Exception:
        return -1
