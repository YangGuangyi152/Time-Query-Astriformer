from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))
from Time_Query_Astriformer import ModelBundle, INPUT_DIVISORS, set_version, save_checkpoint

FEATURES = [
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
DESCRIPTORS = ["TI", "Tm", "Pt", "Im", "Tc", "FI"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def restricted_directory():
    value = os.environ.get("ASTRIFORMER_RESTRICTED_DIR")
    if not value:
        raise ValueError("Individual sensory input is required. Supply --restricted-dir.")
    path = Path(value).resolve()
    if path.is_relative_to(PACKAGE_ROOT):
        raise ValueError("Restricted input must be outside the public package.")
    return path


def result_root(name):
    value = os.environ.get("ASTRIFORMER_OUTPUT_DIR")
    root = Path(value).resolve() if value else PACKAGE_ROOT / "results"
    if os.environ.get("ASTRIFORMER_RESTRICTED_DIR") and root.is_relative_to(PACKAGE_ROOT):
        raise ValueError(
            "Outputs derived from restricted input must be outside the public package."
        )
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_restricted(args):
    os.environ["ASTRIFORMER_RESTRICTED_DIR"] = str(Path(args.restricted_dir).resolve())
    os.environ["ASTRIFORMER_OUTPUT_DIR"] = str(Path(args.output_dir).resolve())
    os.environ["PYTHONPATH"] = (
        str(PACKAGE_ROOT / "code") + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    restricted_directory()
    result_root("check")


def load_neural_inputs(config):
    directory = restricted_directory()
    z = np.load(directory / "retraining_dataset.npz", allow_pickle=False)
    descriptors = pd.read_csv(directory / "descriptors.csv")
    lookup = descriptors.set_index(["wine_id", "panelist_index"])
    wine = z["wine"].astype(int)
    panelist = z["assessor"].astype(int)
    y = np.stack(
        [lookup.loc[(int(w), int(p)), DESCRIPTORS].to_numpy(float) for w, p in zip(wine, panelist)]
    ).astype(np.float32)
    curves = z["curves"].astype(np.float32)
    return {
        "chemistry": z["chemistry_curve_level"].astype(np.float32),
        "curves": curves,
        "curves_scaled": curves / 10.0,
        "times": z["times"].astype(np.float32),
        "wine": wine,
        "panelist": panelist,
        "curve_id": z["curve_ids"].astype(str),
        "descriptors": y,
        "descriptor_names": DESCRIPTORS,
        "eligible": ~np.isin(wine, config["locked_wines_excluded_from_all_analysis"]),
    }


def read_chemistry(path):
    frame = pd.read_csv(path).rename(columns={"p-CA": "p_CA", "K": "KF"})
    missing = set(FEATURES) - set(frame)
    if missing:
        raise ValueError(f"Missing phenolic columns: {sorted(missing)}")
    if "technical_replicate" in frame:
        frame = frame.groupby("wine_id", sort=True, as_index=False)[FEATURES].mean()
    x = frame[FEATURES].to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Phenolic values must be finite.")
    x = x / INPUT_DIVISORS
    frame[FEATURES] = x
    if "wine_id" not in frame:
        frame.insert(0, "wine_id", np.arange(1, len(frame) + 1))
    return frame, x


def add_neural_path():
    path = str(Path(__file__).resolve().parent / "neural")
    if path not in sys.path:
        sys.path.insert(0, path)


def add_audit_path():
    path = str(Path(__file__).resolve().parent / "audit")
    if path not in sys.path:
        sys.path.insert(0, path)


def checkpoint_paths(directory):
    directory = Path(directory)
    paths = {}
    for repeat in range(3):
        for fold in range(7):
            name = f"repeat{repeat}_fold{fold}"
            candidates = [directory / f"{name}.pt", directory / name / "Time_Query_Astriformer.pt"]
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Missing checkpoint for {name} in {directory}")
            paths[repeat, fold] = path
    return paths


def export_time_query_checkpoint(directory, repeat, fold, allow_finetune=True):
    import torch

    directory = Path(directory)
    staged = torch.load(directory / "staged_model.pth", map_location="cpu", weights_only=True)
    selected = staged
    stage = "frozen_teacher"
    controlled_path = directory / "controlled_finetuned_model.pth"
    if allow_finetune and controlled_path.exists():
        controlled = torch.load(controlled_path, map_location="cpu", weights_only=True)
        if controlled["metrics"]["best_epoch"] > 0:
            selected = controlled
            stage = "controlled_finetune"
    with np.load(directory / "fold_preprocessing.npz", allow_pickle=False) as z:
        prep = {
            key: z[key].copy()
            for key in ("x_mean", "x_scale", "descriptor_min", "descriptor_max", "panelist_prior")
        }
    with np.load(restricted_directory() / "retraining_dataset.npz", allow_pickle=False) as z:
        prep["times"] = z["times"].copy()
    config = {
        "model_type": "time_query_astriformer",
        "architecture": read_json(PACKAGE_ROOT / "code/configs/time_query.json")["model"],
        "hyper_connections_version": os.environ.get("ASTRIFORMER_HYPER_VERSION", "0.2.1"),
        "adapter_width": 96,
        "feature_names": FEATURES,
        "descriptor_names": DESCRIPTORS,
        "panelists": 18,
        "input_divisors": INPUT_DIVISORS.tolist(),
        "repeat": repeat,
        "fold": fold,
        "selected_stage": stage,
        "teacher_seed": 20269000 + 100 * repeat + fold,
        "decoder_seed": 20269001 + 100 * repeat + fold,
        "teacher_best_epoch": staged["metrics"]["teacher_best_epoch"],
        "decoder_best_epoch": staged["metrics"]["decoder_best_epoch"],
    }
    frozen = torch.load(directory / "teacher.pth", map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    save_checkpoint(
        directory / "Time_Query_Astriformer.pt", selected["state_dict"], prep, config, frozen
    )
