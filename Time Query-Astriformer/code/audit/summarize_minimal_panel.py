from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data_g import load_batch_g_data, load_batch_g_splits, load_config, outer_wines
from metrics_g import bootstrap_gain_and_coverage, bootstrap_mean, per_curve_metrics
from paths_g import ROOT


def stage_masks(times):
    return {
        "formation": (times >= 0) & (times < 10),
        "peak_early_hold": (times >= 10) & (times < 20),
        "late_decay": (times >= 20) & (times < 30),
    }


def wine_time_errors(observed, predicted, wine, loss):
    rows = []
    for wine_id in np.sort(np.unique(wine)):
        idx = np.flatnonzero(wine == wine_id)
        residual = np.broadcast_to(observed[idx][None], predicted[:, idx].shape) - predicted[:, idx]
        if loss == "MAE":
            rows.append(np.mean(np.abs(residual), axis=(0, 1)))
        else:
            rows.append(np.sqrt(np.mean(residual**2, axis=(0, 1))))
    return np.stack(rows)


def main():
    data = load_batch_g_data()
    split = load_batch_g_splits()
    config = load_config()
    hierarchy = np.load(ROOT / "source_data" / "hierarchy_oof_arrays.npz")
    full = hierarchy["pred_M3"].astype(float)
    m1 = hierarchy["pred_M1"].astype(float)
    minimal = np.full_like(full, np.nan)
    selection = []
    candidate_rows = []
    path_rows = []
    for repeat in range(3):
        for fold in range(7):
            key = f"repeat{repeat}_fold{fold}"
            result_path = ROOT / "checkpoints" / "minimal_panel" / f"{key}_selection.json"
            prediction_path = ROOT / "checkpoints" / "minimal_panel" / f"{key}_outer_prediction.npz"
            if not result_path.exists() or not prediction_path.exists():
                raise RuntimeError(f"Incomplete minimal-panel fold: {key}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            saved = np.load(prediction_path)
            idx = saved["test_indices"].astype(int)
            minimal[repeat, idx] = saved["prediction"]
            selected_groups = [
                group
                for group, features in config["chemical_groups"].items()
                if set(features).intersection(result["group_start"]["features"])
            ]
            prior_error = result["full_panel"]["mean_m1_rmse"]
            group_marginals = []
            for item in result["group_path"]:
                marginal = prior_error - item["mean_rmse"]
                group_marginals.append(f"{item['group']}:{marginal:.8g}")
                path_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "phase": "group_forward",
                        "step": item["step"],
                        "item": item["group"],
                        "panel_size_after_step": len(item["features"]),
                        "features_after_step": ";".join(item["features"]),
                        "mean_inner_rmse_after_step": item["mean_rmse"],
                        "marginal_information_gain_positive_is_better": marginal,
                        "within_full_panel_one_se": item["within_one_se"],
                    }
                )
                prior_error = item["mean_rmse"]
            prior_error = result["group_start"]["mean_rmse"]
            for item in result["refinement_path"]:
                marginal_loss = item["mean_rmse"] - prior_error
                path_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "phase": "compound_backward",
                        "step": item["step"],
                        "item": item["removed"],
                        "panel_size_after_step": len(item["features"]),
                        "features_after_step": ";".join(item["features"]),
                        "mean_inner_rmse_after_step": item["mean_rmse"],
                        "marginal_information_gain_positive_is_better": -marginal_loss,
                        "within_full_panel_one_se": item["mean_rmse"] <= result["one_se_threshold"],
                    }
                )
                prior_error = item["mean_rmse"]
            selection.append(
                {
                    "repeat": repeat,
                    "outer_fold": fold,
                    "full_panel_mean_inner_rmse": result["full_panel"]["mean_rmse"],
                    "full_panel_se_inner_rmse": result["full_panel"]["se_rmse"],
                    "one_se_threshold": result["one_se_threshold"],
                    "group_entry_order": ";".join((x["group"] for x in result["group_path"])),
                    "group_marginal_information_gains": ";".join(group_marginals),
                    "selected_groups_before_compound_refinement": ";".join(selected_groups),
                    "minimal_panel_size": len(result["minimal_features"]),
                    "minimal_features": ";".join(result["minimal_features"]),
                    "minimal_mean_inner_rmse": result["minimal_panel"]["mean_rmse"],
                    "outer_test_used_for_selection": False,
                }
            )
            cache_dir = ROOT / "checkpoints" / "minimal_panel" / key
            for path in sorted(cache_dir.glob("panel_*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                candidate_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "panel_id": payload["panel_id"],
                        "panel_size": payload["panel_size"],
                        "features": ";".join(payload["features"]),
                        "mean_inner_rmse": payload["mean_rmse"],
                        "se_inner_rmse": payload["se_rmse"],
                        "mean_inner_m1_rmse": payload["mean_m1_rmse"],
                        "full_panel_mean_inner_rmse": result["full_panel"]["mean_rmse"],
                        "one_se_threshold": result["one_se_threshold"],
                        "within_full_panel_one_se": payload["mean_rmse"]
                        <= result["one_se_threshold"],
                        "information_coverage_vs_full": (
                            (payload["mean_m1_rmse"] - payload["mean_rmse"])
                            / (payload["mean_m1_rmse"] - result["full_panel"]["mean_rmse"])
                            if abs(payload["mean_m1_rmse"] - result["full_panel"]["mean_rmse"])
                            > 1e-12
                            else np.nan
                        ),
                    }
                )
    if np.isnan(minimal).any():
        raise RuntimeError("Minimal-panel OOF prediction array is incomplete")
    selection_frame = pd.DataFrame(selection)
    selection_frame.to_csv(ROOT / "tables" / "minimal_panel_selection_by_fold.csv", index=False)
    candidate_frame = pd.DataFrame(candidate_rows).drop_duplicates(
        ["repeat", "outer_fold", "panel_id"]
    )
    candidate_frame.to_csv(
        ROOT / "source_data" / "minimal_panel_inner_candidate_evaluations_all_cached.csv",
        index=False,
    )
    pd.DataFrame(path_rows).to_csv(
        ROOT / "source_data" / "minimal_panel_selection_path.csv", index=False
    )
    existing_standardizer = ROOT / "tables" / "minimal_panel_outer_standardization_parameters.csv"
    standardizer_rows = []
    for result in selection:
        repeat, fold = (int(result["repeat"]), int(result["outer_fold"]))
        development, _ = outer_wines(split, repeat, fold)
        features = result["minimal_features"].split(";")
        curve_idx = np.asarray(
            [np.flatnonzero(data.wine == wine)[0] for wine in sorted(development)]
        )
        feature_idx = [data.chemical_names.index(feature) for feature in features]
        transformed = np.sqrt(np.maximum(data.chemistry[curve_idx][:, feature_idx], 0))
        means = transformed.mean(axis=0)
        scales = transformed.std(axis=0, ddof=0)
        scales = np.where(scales < 1e-12, 1.0, scales)
        for feature, mean, scale in zip(features, means, scales):
            standardizer_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": fold,
                    "feature": feature,
                    "sqrt_mean_training_wines": float(mean),
                    "sqrt_scale_training_wines": float(scale),
                    "training_wines": ";".join(map(str, sorted(development))),
                    "reconstructed_from_frozen_training_wines": True,
                }
            )
    pd.DataFrame(standardizer_rows).to_csv(existing_standardizer, index=False)
    frequency_rows = []
    for feature in data.chemical_names:
        selected = selection_frame.minimal_features.str.split(";").apply(lambda x: feature in x)
        group = next(
            (group for group, members in config["chemical_groups"].items() if feature in members)
        )
        frequency_rows.append(
            {
                "level": "compound",
                "item": feature,
                "chemical_group": group,
                "selected_outer_development_sets": int(selected.sum()),
                "selection_frequency": float(selected.mean()),
                "denominator": 21,
            }
        )
    for group, members in config["chemical_groups"].items():
        selected = selection_frame.minimal_features.str.split(";").apply(
            lambda x: bool(set(x).intersection(members))
        )
        entered = pd.DataFrame(path_rows)
        entered = entered[(entered.phase == "group_forward") & (entered.item == group)]
        frequency_rows.append(
            {
                "level": "group",
                "item": group,
                "chemical_group": group,
                "selected_outer_development_sets": int(selected.sum()),
                "selection_frequency": float(selected.mean()),
                "denominator": 21,
                "mean_group_entry_step": float(entered.step.mean()),
                "mean_marginal_information_gain_at_entry": float(
                    entered.marginal_information_gain_positive_is_better.mean()
                ),
            }
        )
    pd.DataFrame(frequency_rows).to_csv(
        ROOT / "tables" / "feature_selection_frequency.csv", index=False
    )
    candidate_frame.to_csv(ROOT / "tables" / "panel_size_vs_information_coverage.csv", index=False)
    np.savez_compressed(
        ROOT / "source_data" / "minimal_panel_oof_predictions.npz",
        prediction=minimal.astype(np.float32),
        observed=data.curves,
        wine=data.wine,
        assessor=data.assessor,
        times=data.times,
    )
    wines = np.sort(np.unique(data.wine))
    rng = np.random.default_rng(config["bootstrap"]["seed"] + 31)
    draws = rng.integers(0, len(wines), (config["bootstrap"]["n_resamples"], len(wines)))
    metric_rows = []
    wine_metric_rows = []
    for label, prediction in {
        "M1_assessor_only": m1,
        "full_15": full,
        "minimal_inner_selected": minimal,
    }.items():
        repeat_frames = []
        for repeat in range(3):
            metrics = per_curve_metrics(data.curves, prediction[repeat], data.times)
            frame = pd.DataFrame({"wine_id": data.wine, **metrics})
            repeat_frames.append(
                frame.groupby("wine_id", as_index=False)
                .mean(numeric_only=True)
                .assign(repeat=repeat)
            )
        wine_metric = (
            pd.concat(repeat_frames)
            .groupby("wine_id", as_index=False)
            .mean(numeric_only=True)
            .set_index("wine_id")
            .loc[wines]
        )
        for wine_id, row in wine_metric.iterrows():
            wine_metric_rows.append(
                {
                    "model": label,
                    "wine_id": int(wine_id),
                    **{
                        column: float(row[column])
                        for column in wine_metric.columns
                        if column != "repeat"
                    },
                }
            )
        for metric in [
            "full_curve_rmse",
            "full_curve_mae",
            "curve_correlation",
            "auc_mae",
            "im_mae",
            "tm_mae_s",
        ]:
            mean, low, high = bootstrap_mean(wine_metric[metric].to_numpy(), draws)
            metric_rows.append(
                {
                    "model": label,
                    "metric": metric,
                    "mean": mean,
                    "wine_bootstrap95_low": low,
                    "wine_bootstrap95_high": high,
                    "n_wines": len(wines),
                }
            )
    pd.DataFrame(metric_rows).to_csv(
        ROOT / "tables" / "full_vs_minimal_panel_performance.csv", index=False
    )
    pd.DataFrame(wine_metric_rows).to_csv(
        ROOT / "source_data" / "full_vs_minimal_panel_wine_level.csv", index=False
    )
    time_rows = []
    stage_rows = []
    for loss in ["MAE", "RMSE"]:
        errors = {
            name: wine_time_errors(data.curves, pred, data.wine, loss)
            for name, pred in {
                "M1_assessor_only": m1,
                "full_15": full,
                "minimal_inner_selected": minimal,
            }.items()
        }
        result = bootstrap_gain_and_coverage(
            errors["full_15"], errors["minimal_inner_selected"], draws
        )
        info_full = errors["M1_assessor_only"] - errors["full_15"]
        info_min = errors["M1_assessor_only"] - errors["minimal_inner_selected"]
        for t, time_s in enumerate(data.times):
            denominator = np.mean(info_full[:, t])
            time_rows.append(
                {
                    "loss": loss,
                    "time_s": float(time_s),
                    "error_full_15": float(errors["full_15"][:, t].mean()),
                    "error_minimal": float(errors["minimal_inner_selected"][:, t].mean()),
                    "minimal_minus_full_error": float(-result["gain"][t]),
                    "minimal_minus_full_ci_low": float(-result["gain_ci_high"][t]),
                    "minimal_minus_full_ci_high": float(-result["gain_ci_low"][t]),
                    "chemical_information_coverage": (
                        float(np.mean(info_min[:, t]) / denominator)
                        if abs(denominator) > 1e-12
                        else np.nan
                    ),
                    "negative_values_retained": True,
                }
            )
        for stage, mask in stage_masks(data.times).items():
            if loss == "MAE":
                stage_error = {name: value[:, mask].mean(axis=1) for name, value in errors.items()}
            else:
                stage_error = {
                    name: np.sqrt(np.mean(value[:, mask] ** 2, axis=1))
                    for name, value in errors.items()
                }
            result_stage = bootstrap_gain_and_coverage(
                stage_error["full_15"], stage_error["minimal_inner_selected"], draws
            )
            info_full_stage = stage_error["M1_assessor_only"] - stage_error["full_15"]
            info_min_stage = stage_error["M1_assessor_only"] - stage_error["minimal_inner_selected"]
            stage_rows.append(
                {
                    "loss": loss,
                    "stage": stage,
                    "n_time_points": int(mask.sum()),
                    "error_full_15": float(stage_error["full_15"].mean()),
                    "error_minimal": float(stage_error["minimal_inner_selected"].mean()),
                    "minimal_minus_full_error": float(-result_stage["gain"]),
                    "minimal_minus_full_ci_low": float(-result_stage["gain_ci_high"]),
                    "minimal_minus_full_ci_high": float(-result_stage["gain_ci_low"]),
                    "chemical_information_coverage": (
                        float(info_min_stage.mean() / info_full_stage.mean())
                        if abs(info_full_stage.mean()) > 1e-12
                        else np.nan
                    ),
                }
            )
    pd.DataFrame(time_rows).to_csv(
        ROOT / "tables" / "full_vs_minimal_panel_timewise.csv", index=False
    )
    pd.DataFrame(stage_rows).to_csv(
        ROOT / "source_data" / "full_vs_minimal_panel_stagewise.csv", index=False
    )
    print(
        json.dumps(
            {
                "complete": True,
                "panel_size_counts": selection_frame.minimal_panel_size.value_counts()
                .sort_index()
                .to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
