from __future__ import annotations
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from data_g import load_batch_g_data, load_batch_g_splits, load_config, outer_wines
from metrics_g import bootstrap_gain_and_coverage, bootstrap_mean, per_curve_metrics
from paths_g import BATCH_D, BATCH_E, ROOT, assert_allowed_input

HIERARCHY = ["M0", "M1", "M2", "M3"]
DIRECT = ["Direct_PLS", "Direct_RF", "Direct_XGBoost"]
TRANSITIONS = [
    ("M0", "M1", "assessor_gain"),
    ("M1", "M2", "shared_chemistry_gain"),
    ("M2", "M3", "conditioned_gain"),
]
ERROR_METRICS = ["full_curve_rmse", "full_curve_mae", "auc_mae", "im_mae", "tm_mae_s"]


def stage_masks(times):
    return {
        "formation": (times >= 0) & (times < 10),
        "peak_early_hold": (times >= 10) & (times < 20),
        "late_decay": (times >= 20) & (times < 30),
    }


def main():
    config = load_config()
    data = load_batch_g_data()
    split = load_batch_g_splits()
    frozen_npz = np.load(
        assert_allowed_input(BATCH_E / "source_data" / "frozen_outer_predictions.npz"),
        allow_pickle=True,
    )
    n_repeat, n_curve, n_time = (3, len(data.curves), len(data.times))
    arrays = {
        model: np.full((n_repeat, n_curve, n_time), np.nan, np.float32) for model in HIERARCHY
    }
    components = {
        name: np.full((n_repeat, n_curve, n_time), np.nan, np.float32)
        for name in ["mu", "a", "f", "g"]
    }
    fold_id = np.full((n_repeat, n_curve), -1, dtype=np.int16)
    scaler_rows = []
    for repeat in range(3):
        for fold in range(7):
            development, test_wines = outer_wines(split, repeat, fold)
            test_idx = np.flatnonzero(np.isin(data.wine, test_wines))
            fold_id[repeat, test_idx] = fold
            prepared_members = joblib.load(
                assert_allowed_input(
                    BATCH_E / "models" / f"structured_prepared_repeat{repeat}_fold{fold}.joblib"
                )
            )
            prepared = prepared_members[0]
            mu_curve = (10.0 * prepared.population_curve).astype(np.float32)
            mu = np.repeat(mu_curve[None, :], len(test_idx), axis=0)
            a = frozen_npz["Structured_assessor_main"][repeat, test_idx].astype(np.float32)
            base = frozen_npz["Structured_shared_chemistry"][repeat, test_idx].astype(np.float32)
            g = frozen_npz["Structured_centered_interaction"][repeat, test_idx].astype(np.float32)
            m3 = frozen_npz["Structured_TimeQuery"][repeat, test_idx].astype(np.float32)
            f = base - mu
            m0 = mu
            m1 = mu + a
            m2 = base + a
            reconstruction = float(np.max(np.abs(m2 + g - m3)))
            if reconstruction > 2e-05:
                raise RuntimeError(
                    f"Frozen Batch E component reconstruction failed: {repeat}/{fold}: {reconstruction}"
                )
            for name, value in {"M0": m0, "M1": m1, "M2": m2, "M3": m3}.items():
                arrays[name][repeat, test_idx] = value
            for name, value in {"mu": mu, "a": a, "f": f, "g": g}.items():
                components[name][repeat, test_idx] = value
            for chemical, mean, scale in zip(
                data.chemical_names, prepared.scaler.mean_, prepared.scaler.scale_
            ):
                scaler_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "model": "Structured_TimeQuery",
                        "chemical": chemical,
                        "sqrt_mean_training_wines": float(mean),
                        "sqrt_scale_training_wines": float(scale),
                        "n_training_wines": len(development),
                        "training_wines": ";".join(map(str, sorted(development))),
                    }
                )
            direct_checkpoint = joblib.load(
                assert_allowed_input(
                    BATCH_E / "models" / f"direct_models_repeat{repeat}_fold{fold}.joblib"
                )
            )
            for family, model in direct_checkpoint["models"].items():
                for chemical, mean, scale in zip(
                    data.chemical_names, model.scaler_.mean_, model.scaler_.scale_
                ):
                    scaler_rows.append(
                        {
                            "repeat": repeat,
                            "outer_fold": fold,
                            "model": f"Direct_{family}",
                            "chemical": chemical,
                            "sqrt_mean_training_wines": float(mean),
                            "sqrt_scale_training_wines": float(scale),
                            "n_training_wines": len(development),
                            "training_wines": ";".join(map(str, sorted(development))),
                        }
                    )
    if any((np.isnan(value).any() for value in [*arrays.values(), *components.values()])) or np.any(
        fold_id < 0
    ):
        raise RuntimeError("Incomplete Batch G hierarchy extraction")
    pd.DataFrame(scaler_rows).to_csv(
        ROOT / "tables" / "training_fold_standardization_parameters.csv", index=False
    )
    payload = {
        "observed": data.curves,
        "wine": data.wine,
        "assessor": data.assessor,
        "curve_ids": data.curve_ids,
        "times": data.times,
        "fold_id": fold_id,
    }
    payload.update({f"pred_{key}": value for key, value in arrays.items()})
    payload.update({f"component_{key}": value for key, value in components.items()})
    payload.update({name: frozen_npz[name] for name in DIRECT})
    np.savez_compressed(ROOT / "source_data" / "hierarchy_oof_arrays.npz", **payload)
    long_parts = []
    for repeat in range(3):
        frame = pd.DataFrame(
            {
                "wine_id": np.repeat(data.wine, n_time),
                "assessor_id": np.repeat(np.asarray(data.assessor_names)[data.assessor], n_time),
                "assessor_index": np.repeat(data.assessor, n_time),
                "curve_id": np.repeat(data.curve_ids, n_time),
                "repeat": repeat,
                "fold": np.repeat(fold_id[repeat], n_time),
                "time_s": np.tile(data.times, n_curve),
                "observed": data.curves.reshape(-1),
                **{f"pred_{model}": arrays[model][repeat].reshape(-1) for model in HIERARCHY},
                **{name: components[name][repeat].reshape(-1) for name in ["mu", "a", "f", "g"]},
            }
        )
        long_parts.append(frame)
    long = pd.concat(long_parts, ignore_index=True)
    long.to_parquet(
        ROOT / "source_data" / "oof_hierarchy_predictions_long.parquet",
        index=False,
        compression="zstd",
    )
    long.to_csv(ROOT / "source_data" / "oof_hierarchy_predictions_long.csv", index=False)
    curve_rows = []
    model_predictions = {**arrays, **{name: frozen_npz[name].astype(np.float32) for name in DIRECT}}
    for model, predictions in model_predictions.items():
        for repeat in range(3):
            metrics = per_curve_metrics(data.curves, predictions[repeat], data.times)
            for idx in range(n_curve):
                curve_rows.append(
                    {
                        "model": model,
                        "repeat": repeat,
                        "wine_id": int(data.wine[idx]),
                        "assessor_id": data.assessor_names[data.assessor[idx]],
                        "curve_id": data.curve_ids[idx],
                        **{key: float(value[idx]) for key, value in metrics.items()},
                    }
                )
    curve_metric = pd.DataFrame(curve_rows)
    curve_metric.to_parquet(ROOT / "source_data" / "curve_level_oof_metrics.parquet", index=False)
    wine_repeat = curve_metric.groupby(["model", "repeat", "wine_id"], as_index=False).mean(
        numeric_only=True
    )
    wine_metric = wine_repeat.groupby(["model", "wine_id"], as_index=False).mean(numeric_only=True)
    wine_metric.to_csv(ROOT / "source_data" / "wine_level_model_metrics.csv", index=False)
    wines = np.sort(np.unique(data.wine))
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    draws = rng.integers(0, len(wines), size=(config["bootstrap"]["n_resamples"], len(wines)))
    performance_rows = []
    for model in [*HIERARCHY, *DIRECT]:
        block = wine_metric[wine_metric.model == model].set_index("wine_id").loc[wines]
        for metric in [
            "full_curve_rmse",
            "full_curve_mae",
            "curve_correlation",
            "auc_mae",
            "im_mae",
            "tm_mae_s",
        ]:
            mean, low, high = bootstrap_mean(block[metric].to_numpy(), draws)
            performance_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n_wines": len(wines),
                    "mean": mean,
                    "wine_bootstrap95_low": low,
                    "wine_bootstrap95_high": high,
                    "macro_order": "assessors within wine/repeat, then repeats within wine, then wines",
                }
            )
    pd.DataFrame(performance_rows).to_csv(
        ROOT / "tables" / "model_hierarchy_performance.csv", index=False
    )
    paired_rows = []
    for baseline, augmented, gain_name in TRANSITIONS:
        left = wine_metric[wine_metric.model == baseline].set_index("wine_id").loc[wines]
        right = wine_metric[wine_metric.model == augmented].set_index("wine_id").loc[wines]
        for wine in wines:
            row = {
                "wine_id": int(wine),
                "transition": f"{baseline}_to_{augmented}",
                "gain_name": gain_name,
            }
            for metric in ERROR_METRICS:
                row[f"{metric}_gain"] = float(left.loc[wine, metric] - right.loc[wine, metric])
            row["curve_correlation_gain"] = float(
                right.loc[wine, "curve_correlation"] - left.loc[wine, "curve_correlation"]
            )
            paired_rows.append(row)
    pd.DataFrame(paired_rows).to_csv(ROOT / "tables" / "wine_level_paired_gain.csv", index=False)
    wine_time_error = {loss: {model: [] for model in HIERARCHY} for loss in ["MAE", "RMSE"]}
    for wine in wines:
        idx = np.flatnonzero(data.wine == wine)
        observed = np.broadcast_to(data.curves[idx][None], (3, len(idx), n_time))
        for model in HIERARCHY:
            residual = observed - arrays[model][:, idx]
            wine_time_error["MAE"][model].append(np.mean(np.abs(residual), axis=(0, 1)))
            wine_time_error["RMSE"][model].append(np.sqrt(np.mean(residual**2, axis=(0, 1))))
    for loss in wine_time_error:
        for model in HIERARCHY:
            wine_time_error[loss][model] = np.stack(wine_time_error[loss][model])
    time_rows = []
    for loss in ["MAE", "RMSE"]:
        for baseline, augmented, gain_name in TRANSITIONS:
            result = bootstrap_gain_and_coverage(
                wine_time_error[loss][baseline], wine_time_error[loss][augmented], draws
            )
            for t, time_s in enumerate(data.times):
                time_rows.append(
                    {
                        "loss": loss,
                        "transition": f"{baseline}_to_{augmented}",
                        "gain_name": gain_name,
                        "time_s": float(time_s),
                        "error_baseline": float(result["baseline"][t]),
                        "error_augmented": float(result["augmented"][t]),
                        "gain": float(result["gain"][t]),
                        "gain_ci_low": float(result["gain_ci_low"][t]),
                        "gain_ci_high": float(result["gain_ci_high"][t]),
                        "coverage": float(result["coverage"][t]),
                        "coverage_ci_low": float(result["coverage_ci_low"][t]),
                        "coverage_ci_high": float(result["coverage_ci_high"][t]),
                        "negative_values_retained": True,
                    }
                )
    pd.DataFrame(time_rows).to_csv(ROOT / "tables" / "timewise_information_gain.csv", index=False)
    stage_rows = []
    masks = stage_masks(data.times)
    for loss in ["MAE", "RMSE"]:
        for stage, mask in masks.items():
            stage_error = {model: [] for model in HIERARCHY}
            for wine in wines:
                idx = np.flatnonzero(data.wine == wine)
                observed = np.broadcast_to(
                    data.curves[idx][:, mask][None, ...], (3, len(idx), mask.sum())
                )
                for model in HIERARCHY:
                    residual = observed - arrays[model][:, idx][:, :, mask]
                    value = (
                        np.mean(np.abs(residual))
                        if loss == "MAE"
                        else np.sqrt(np.mean(residual**2))
                    )
                    stage_error[model].append(value)
            for baseline, augmented, gain_name in TRANSITIONS:
                result = bootstrap_gain_and_coverage(
                    np.asarray(stage_error[baseline]), np.asarray(stage_error[augmented]), draws
                )
                stage_rows.append(
                    {
                        "loss": loss,
                        "stage": stage,
                        "n_time_points": int(mask.sum()),
                        "start_s": float(data.times[mask][0]),
                        "last_observed_s": float(data.times[mask][-1]),
                        "transition": f"{baseline}_to_{augmented}",
                        "gain_name": gain_name,
                        "error_baseline": float(result["baseline"]),
                        "error_augmented": float(result["augmented"]),
                        "gain": float(result["gain"]),
                        "gain_ci_low": float(result["gain_ci_low"]),
                        "gain_ci_high": float(result["gain_ci_high"]),
                        "coverage": float(result["coverage"]),
                        "coverage_ci_low": float(result["coverage_ci_low"]),
                        "coverage_ci_high": float(result["coverage_ci_high"]),
                        "negative_values_retained": True,
                    }
                )
    pd.DataFrame(stage_rows).to_csv(ROOT / "tables" / "stagewise_information_gain.csv", index=False)
    manifest = {
        "n_point_rows": len(long),
        "expected_point_rows": 3 * 759 * 150,
        "m3_identical_to_frozen_batch_e": bool(
            np.array_equal(arrays["M3"], frozen_npz["Structured_TimeQuery"])
        ),
        "component_reconstruction_max_abs": float(
            np.max(
                np.abs(
                    arrays["M3"]
                    - (components["mu"] + components["a"] + components["f"] + components["g"])
                )
            )
        ),
        "statistics_unit": "wine after assessor-within-repeat and repeat-within-wine macro averaging",
        "test_labels_used_for_model_training": False,
    }
    (ROOT / "reports" / "hierarchy_extraction_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
