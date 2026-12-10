from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from data_g import inner_wines, load_batch_g_data, load_batch_g_splits, load_config, outer_wines
from paths_g import BATCH_D, BATCH_E, ROOT
from data_e import indices_for_wines
from structured_timequery import StructuredTimeQueryRegressor
import timequery_v3_interaction as interaction_module


def macro_rmse(observed, predicted, wine):
    curve_rmse = np.sqrt(np.mean((observed - predicted) ** 2, axis=1))
    return float(np.mean([curve_rmse[wine == w].mean() for w in np.unique(wine)]))


def panel_id(features):
    text = ";".join(sorted(features))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def subset_data(data, features):
    indices = [data.chemical_names.index(feature) for feature in features]
    return replace(data, chemistry=data.chemistry[:, indices].copy(), chemical_names=list(features))


def fit_frozen_regressor(data, train_indices, seed_offset, device=None):
    original = interaction_module.prepare_individual_training
    cached = None

    def prepare_once(local_data, local_indices, seed):
        nonlocal cached
        if cached is None:
            cached = original(local_data, local_indices, seed)
        return cached

    interaction_module.prepare_individual_training = prepare_once
    try:
        return StructuredTimeQueryRegressor(device=device).fit(
            data, train_indices, seed_offset=seed_offset
        )
    finally:
        interaction_module.prepare_individual_training = original


def evaluate_panel(
    data, split, development, inner, features, repeat, outer_fold, cache_dir, device=None
):
    pid = panel_id(features)
    path = cache_dir / f"panel_{pid}.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["features"] == list(features):
            return payload
    subset = subset_data(data, features)
    fold_rows = []
    for inner_fold, validation_wines in inner.items():
        training_wines = np.setdiff1d(development, validation_wines)
        train_idx = indices_for_wines(subset, training_wines)
        val_idx = indices_for_wines(subset, validation_wines)
        model = fit_frozen_regressor(
            subset, train_idx, 1000 * repeat + 100 * outer_fold + inner_fold, device
        )
        prediction = model.predict(subset, val_idx)
        prepared = model.members_[0][1]
        mu = np.repeat((10.0 * prepared.population_curve)[None], len(val_idx), axis=0)
        a = 10.0 * prepared.assessor_effect[subset.assessor[val_idx]]
        m1 = mu + a
        fold_rows.append(
            {
                "inner_fold": int(inner_fold),
                "rmse": macro_rmse(subset.curves[val_idx], prediction, subset.wine[val_idx]),
                "m1_rmse": macro_rmse(subset.curves[val_idx], m1, subset.wine[val_idx]),
                "n_train_wines": len(training_wines),
                "n_validation_wines": len(validation_wines),
            }
        )
    values = np.asarray([row["rmse"] for row in fold_rows])
    payload = {
        "panel_id": pid,
        "features": list(features),
        "panel_size": len(features),
        "mean_rmse": float(values.mean()),
        "se_rmse": float(values.std(ddof=1) / np.sqrt(len(values))),
        "mean_m1_rmse": float(np.mean([row["m1_rmse"] for row in fold_rows])),
        "folds": fold_rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", default="0,1,2", help="Comma-separated repeat indices")
    parser.add_argument(
        "--outer-folds", default="0,1,2,3,4,5,6", help="Comma-separated outer-fold indices"
    )
    parser.add_argument(
        "--worker-only",
        action="store_true",
        help="Write fold checkpoints only; final tables are rebuilt by summarize_minimal_panel.py",
    )
    parser.add_argument("--device", choices=["cpu", "mps"], default=None)
    args = parser.parse_args()
    repeat_values = [int(value) for value in args.repeats.split(",")]
    fold_values = [int(value) for value in args.outer_folds.split(",")]
    config = load_config()
    data = load_batch_g_data()
    split = load_batch_g_splits()
    groups = config["chemical_groups"]
    all_features = list(data.chemical_names)
    selection_rows = []
    evaluation_rows = []
    outer_standardizer_rows = []
    for repeat in repeat_values:
        for outer_fold in fold_values:
            key = f"repeat{repeat}_fold{outer_fold}"
            result_path = ROOT / "checkpoints" / "minimal_panel" / f"{key}_selection.json"
            output_path = ROOT / "checkpoints" / "minimal_panel" / f"{key}_outer_prediction.npz"
            cache_dir = ROOT / "checkpoints" / "minimal_panel" / key
            cache_dir.mkdir(parents=True, exist_ok=True)
            development, test_wines = outer_wines(split, repeat, outer_fold)
            inner = inner_wines(split, repeat, outer_fold)
            if result_path.exists() and output_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                print(f"already complete {key}: {result['minimal_features']}", flush=True)
            else:
                full = evaluate_panel(
                    data,
                    split,
                    development,
                    inner,
                    all_features,
                    repeat,
                    outer_fold,
                    cache_dir,
                    args.device,
                )
                threshold = full["mean_rmse"] + full["se_rmse"]
                current_features = []
                remaining = list(groups)
                group_path = []
                step = 0
                while remaining:
                    step += 1
                    candidates = []
                    for group in remaining:
                        candidate_features = [
                            feature
                            for feature in all_features
                            if feature in set(current_features) | set(groups[group])
                        ]
                        evaluated = evaluate_panel(
                            data,
                            split,
                            development,
                            inner,
                            candidate_features,
                            repeat,
                            outer_fold,
                            cache_dir,
                            args.device,
                        )
                        candidates.append((group, evaluated))
                    chosen_group, chosen = min(
                        candidates,
                        key=lambda item: (item[1]["mean_rmse"], item[1]["panel_size"], item[0]),
                    )
                    for group, evaluated in candidates:
                        evaluation_rows.append(
                            {
                                "repeat": repeat,
                                "outer_fold": outer_fold,
                                "phase": "group_forward",
                                "step": step,
                                "candidate_added_or_removed": group,
                                "selected_at_step": group == chosen_group,
                                "full_panel_mean_rmse": full["mean_rmse"],
                                "full_panel_se": full["se_rmse"],
                                "one_se_threshold": threshold,
                                **{
                                    key: evaluated[key]
                                    for key in [
                                        "panel_id",
                                        "features",
                                        "panel_size",
                                        "mean_rmse",
                                        "se_rmse",
                                        "mean_m1_rmse",
                                    ]
                                },
                            }
                        )
                    current_features = chosen["features"]
                    remaining.remove(chosen_group)
                    group_path.append(
                        {
                            "step": step,
                            "group": chosen_group,
                            "features": current_features,
                            "mean_rmse": chosen["mean_rmse"],
                            "within_one_se": chosen["mean_rmse"] <= threshold,
                        }
                    )
                eligible_group_steps = [row for row in group_path if row["within_one_se"]]
                group_start = (
                    min(
                        eligible_group_steps,
                        key=lambda row: (len(row["features"]), row["mean_rmse"]),
                    )
                    if eligible_group_steps
                    else group_path[-1]
                )
                current_features = list(group_start["features"])
                refinement_path = []
                refinement_step = 0
                while len(current_features) > 1:
                    refinement_step += 1
                    candidates = []
                    for feature in current_features:
                        candidate_features = [name for name in current_features if name != feature]
                        evaluated = evaluate_panel(
                            data,
                            split,
                            development,
                            inner,
                            candidate_features,
                            repeat,
                            outer_fold,
                            cache_dir,
                            args.device,
                        )
                        candidates.append((feature, evaluated))
                    eligible = [
                        (feature, evaluated)
                        for feature, evaluated in candidates
                        if evaluated["mean_rmse"] <= threshold
                    ]
                    for feature, evaluated in candidates:
                        evaluation_rows.append(
                            {
                                "repeat": repeat,
                                "outer_fold": outer_fold,
                                "phase": "compound_backward",
                                "step": refinement_step,
                                "candidate_added_or_removed": feature,
                                "selected_at_step": False,
                                "full_panel_mean_rmse": full["mean_rmse"],
                                "full_panel_se": full["se_rmse"],
                                "one_se_threshold": threshold,
                                **{
                                    key: evaluated[key]
                                    for key in [
                                        "panel_id",
                                        "features",
                                        "panel_size",
                                        "mean_rmse",
                                        "se_rmse",
                                        "mean_m1_rmse",
                                    ]
                                },
                            }
                        )
                    if not eligible:
                        break
                    removed, chosen = min(
                        eligible, key=lambda item: (item[1]["mean_rmse"], item[0])
                    )
                    evaluation_rows[
                        -len(candidates) + [feature for feature, _ in candidates].index(removed)
                    ]["selected_at_step"] = True
                    current_features = list(chosen["features"])
                    refinement_path.append(
                        {
                            "step": refinement_step,
                            "removed": removed,
                            "features": current_features,
                            "mean_rmse": chosen["mean_rmse"],
                        }
                    )
                minimal = evaluate_panel(
                    data,
                    split,
                    development,
                    inner,
                    current_features,
                    repeat,
                    outer_fold,
                    cache_dir,
                    args.device,
                )
                result = {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "full_panel": full,
                    "one_se_threshold": threshold,
                    "group_path": group_path,
                    "group_start": group_start,
                    "refinement_path": refinement_path,
                    "minimal_features": current_features,
                    "minimal_panel": minimal,
                    "outer_test_used_for_selection": False,
                }
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result_path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                subset = subset_data(data, current_features)
                train_idx = indices_for_wines(subset, development)
                test_idx = indices_for_wines(subset, test_wines)
                model = fit_frozen_regressor(
                    subset, train_idx, 100 * repeat + outer_fold, args.device
                )
                prediction = model.predict(subset, test_idx)
                np.savez_compressed(
                    output_path,
                    test_indices=test_idx,
                    prediction=prediction.astype(np.float32),
                    features=np.asarray(current_features),
                )
                prepared = model.members_[0][1]
                fold_standardizer_rows = []
                for feature, mean, scale in zip(
                    current_features, prepared.scaler.mean_, prepared.scaler.scale_
                ):
                    row = {
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "feature": feature,
                        "sqrt_mean_training_wines": float(mean),
                        "sqrt_scale_training_wines": float(scale),
                        "training_wines": ";".join(map(str, sorted(development))),
                    }
                    outer_standardizer_rows.append(row)
                    fold_standardizer_rows.append(row)
                pd.DataFrame(fold_standardizer_rows).to_csv(
                    ROOT / "checkpoints" / "minimal_panel" / f"{key}_outer_standardization.csv",
                    index=False,
                )
                print(
                    f"completed {key}: size={len(current_features)} features={current_features}",
                    flush=True,
                )
            selection_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "full_panel_mean_inner_rmse": result["full_panel"]["mean_rmse"],
                    "full_panel_se_inner_rmse": result["full_panel"]["se_rmse"],
                    "one_se_threshold": result["one_se_threshold"],
                    "group_entry_order": ";".join((row["group"] for row in result["group_path"])),
                    "selected_groups_before_compound_refinement": ";".join(
                        [
                            group
                            for group, features in groups.items()
                            if set(features) & set(result["group_start"]["features"])
                        ]
                    ),
                    "minimal_panel_size": len(result["minimal_features"]),
                    "minimal_features": ";".join(result["minimal_features"]),
                    "minimal_mean_inner_rmse": result["minimal_panel"]["mean_rmse"],
                    "outer_test_used_for_selection": False,
                }
            )
    if not args.worker_only:
        pd.DataFrame(selection_rows).to_csv(
            ROOT / "tables" / "minimal_panel_selection_by_fold.csv", index=False
        )
        if evaluation_rows:
            frame = pd.DataFrame(evaluation_rows)
            frame["features"] = frame.features.apply(
                lambda value: ";".join(value) if isinstance(value, list) else value
            )
            frame.to_csv(
                ROOT / "source_data" / "minimal_panel_inner_candidate_evaluations.csv", index=False
            )
        if outer_standardizer_rows:
            pd.DataFrame(outer_standardizer_rows).to_csv(
                ROOT / "tables" / "minimal_panel_outer_standardization_parameters.csv", index=False
            )
    print(
        json.dumps(
            {
                "n_outer_selections": len(selection_rows),
                "panel_sizes": pd.Series([row["minimal_panel_size"] for row in selection_rows])
                .value_counts()
                .sort_index()
                .to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
