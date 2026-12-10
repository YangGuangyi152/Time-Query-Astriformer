from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from data_g import load_batch_g_data, load_batch_g_splits, load_config, outer_wines
from paths_g import BATCH_D, BATCH_E, ROOT
from data_e import indices_for_wines
from structured_timequery import StructuredTimeQueryRegressor


def definitions(mode: str, config: dict):
    if mode == "group":
        return {
            f"group__{group}": chemicals for group, chemicals in config["chemical_groups"].items()
        }
    selection_path = ROOT / "reports" / "group_ablation_selection.json"
    if not selection_path.exists():
        raise RuntimeError("Run and summarize group ablation before compound ablation")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    return {
        f"compound__{chemical}": [chemical]
        for group in selection["selected_groups"]
        for chemical in config["chemical_groups"][group]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["group", "compound"], required=True)
    args = parser.parse_args()
    config = load_config()
    data = load_batch_g_data()
    split = load_batch_g_splits()
    tasks = definitions(args.mode, config)
    history_rows = []
    standardizer_rows = []
    for task_name, removed in tasks.items():
        keep = [i for i, name in enumerate(data.chemical_names) if name not in removed]
        subset = replace(
            data,
            chemistry=data.chemistry[:, keep].copy(),
            chemical_names=[data.chemical_names[i] for i in keep],
        )
        task_dir = ROOT / "checkpoints" / "feature_ablations" / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        for repeat in range(3):
            for fold in range(7):
                output = task_dir / f"repeat{repeat}_fold{fold}.npz"
                if output.exists():
                    loaded = np.load(output)
                    if loaded["prediction"].shape[1] == len(data.times):
                        print(f"already complete {task_name} r{repeat} f{fold}", flush=True)
                        continue
                development, test_wines = outer_wines(split, repeat, fold)
                train_idx = indices_for_wines(subset, development)
                test_idx = indices_for_wines(subset, test_wines)
                model = StructuredTimeQueryRegressor().fit(
                    subset, train_idx, seed_offset=100 * repeat + fold
                )
                prediction = model.predict(subset, test_idx)
                np.savez_compressed(
                    output,
                    test_indices=test_idx,
                    prediction=prediction.astype(np.float32),
                    removed=np.asarray(removed),
                    retained=np.asarray(subset.chemical_names),
                )
                for row in model.training_history_:
                    history_rows.append(
                        {
                            "mode": args.mode,
                            "ablation": task_name,
                            "repeat": repeat,
                            "outer_fold": fold,
                            **row,
                        }
                    )
                prepared = model.members_[0][1]
                for chemical, mean, scale in zip(
                    subset.chemical_names, prepared.scaler.mean_, prepared.scaler.scale_
                ):
                    standardizer_rows.append(
                        {
                            "mode": args.mode,
                            "ablation": task_name,
                            "repeat": repeat,
                            "outer_fold": fold,
                            "chemical": chemical,
                            "sqrt_mean_training_wines": float(mean),
                            "sqrt_scale_training_wines": float(scale),
                            "training_wines": ";".join(map(str, sorted(development))),
                        }
                    )
                print(f"completed {task_name} r{repeat} f{fold}", flush=True)
    if history_rows:
        path = ROOT / "source_data" / f"{args.mode}_ablation_training_history.csv"
        new = pd.DataFrame(history_rows)
        if path.exists():
            new = pd.concat([pd.read_csv(path), new], ignore_index=True).drop_duplicates(
                ["ablation", "repeat", "outer_fold", "member_index", "epoch"], keep="last"
            )
        new.to_csv(path, index=False)
    if standardizer_rows:
        path = ROOT / "tables" / f"{args.mode}_ablation_standardization_parameters.csv"
        new = pd.DataFrame(standardizer_rows)
        if path.exists():
            new = pd.concat([pd.read_csv(path), new], ignore_index=True).drop_duplicates(
                ["ablation", "repeat", "outer_fold", "chemical"], keep="last"
            )
        new.to_csv(path, index=False)
    expected = len(tasks) * 21
    files = [
        path
        for task_name in tasks
        for path in (ROOT / "checkpoints" / "feature_ablations" / task_name).glob(
            "repeat*_fold*.npz"
        )
    ]
    if len(files) != expected:
        raise RuntimeError(f"Ablation incomplete: {len(files)}/{expected}")
    print(
        json.dumps(
            {"mode": args.mode, "n_ablations": len(tasks), "n_outer_fits": len(files)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
