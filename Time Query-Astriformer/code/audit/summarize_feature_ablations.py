from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data_g import load_batch_g_data, load_config
from metrics_g import bootstrap_gain_and_coverage, bootstrap_mean, per_curve_metrics
from paths_g import ROOT


def definitions(mode, config):
    if mode == "group":
        return {
            f"group__{group}": (group, chemicals)
            for group, chemicals in config["chemical_groups"].items()
        }
    selection = json.loads(
        (ROOT / "reports" / "group_ablation_selection.json").read_text(encoding="utf-8")
    )
    return {
        f"compound__{chemical}": (group, [chemical])
        for group in selection["selected_groups"]
        for chemical in config["chemical_groups"][group]
    }


def load_predictions(tasks, n_curve, n_time):
    result = {}
    for task in tasks:
        array = np.full((3, n_curve, n_time), np.nan, np.float32)
        for repeat in range(3):
            for fold in range(7):
                z = np.load(
                    ROOT
                    / "checkpoints"
                    / "feature_ablations"
                    / task
                    / f"repeat{repeat}_fold{fold}.npz"
                )
                array[repeat, z["test_indices"]] = z["prediction"]
        if np.isnan(array).any():
            raise RuntimeError(f"Incomplete ablation predictions: {task}")
        result[task] = array
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["group", "compound"], required=True)
    args = parser.parse_args()
    config = load_config()
    data = load_batch_g_data()
    definitions_map = definitions(args.mode, config)
    predictions = load_predictions(definitions_map, len(data.curves), len(data.times))
    hierarchy = np.load(ROOT / "source_data" / "hierarchy_oof_arrays.npz")
    full = hierarchy["pred_M3"]
    wines = np.sort(np.unique(data.wine))
    rng = np.random.default_rng(config["bootstrap"]["seed"] + (0 if args.mode == "group" else 1000))
    draws = rng.integers(0, len(wines), size=(config["bootstrap"]["n_resamples"], len(wines)))
    full_rows, wine_rows, time_rows, stage_rows = ([], [], [], [])
    stage_masks = {
        "formation": (data.times >= 0) & (data.times < 10),
        "peak_early_hold": (data.times >= 10) & (data.times < 20),
        "late_decay": (data.times >= 20) & (data.times < 30),
    }
    for task, array in predictions.items():
        group, removed = definitions_map[task]
        per_wine_full = []
        per_wine_ablated = []
        wine_time = {"MAE": {"full": [], "ablated": []}, "RMSE": {"full": [], "ablated": []}}
        stage_error = {
            loss: {stage: {"full": [], "ablated": []} for stage in stage_masks}
            for loss in ["MAE", "RMSE"]
        }
        metric_by_wine = {
            metric: {"full": [], "ablated": []}
            for metric in [
                "full_curve_rmse",
                "full_curve_mae",
                "curve_correlation",
                "auc_mae",
                "im_mae",
                "tm_mae_s",
            ]
        }
        for wine in wines:
            idx = np.flatnonzero(data.wine == wine)
            observed_repeated = np.broadcast_to(
                data.curves[idx][None], (3, len(idx), len(data.times))
            )
            for repeat in range(3):
                full_metric = per_curve_metrics(data.curves[idx], full[repeat, idx], data.times)
                ablated_metric = per_curve_metrics(data.curves[idx], array[repeat, idx], data.times)
                for metric in metric_by_wine:
                    metric_by_wine[metric]["full"].append(
                        (wine, repeat, float(full_metric[metric].mean()))
                    )
                    metric_by_wine[metric]["ablated"].append(
                        (wine, repeat, float(ablated_metric[metric].mean()))
                    )
            for label, prediction in [("full", full[:, idx]), ("ablated", array[:, idx])]:
                residual = observed_repeated - prediction
                wine_time["MAE"][label].append(np.mean(np.abs(residual), axis=(0, 1)))
                wine_time["RMSE"][label].append(np.sqrt(np.mean(residual**2, axis=(0, 1))))
                for stage, mask in stage_masks.items():
                    stage_error["MAE"][stage][label].append(np.mean(np.abs(residual[:, :, mask])))
                    stage_error["RMSE"][stage][label].append(
                        np.sqrt(np.mean(residual[:, :, mask] ** 2))
                    )
        for metric, values in metric_by_wine.items():
            full_frame = (
                pd.DataFrame(values["full"], columns=["wine_id", "repeat", "value"])
                .groupby("wine_id")
                .value.mean()
                .reindex(wines)
            )
            ablated_frame = (
                pd.DataFrame(values["ablated"], columns=["wine_id", "repeat", "value"])
                .groupby("wine_id")
                .value.mean()
                .reindex(wines)
            )
            if metric == "curve_correlation":
                loss = full_frame.to_numpy() - ablated_frame.to_numpy()
            else:
                loss = ablated_frame.to_numpy() - full_frame.to_numpy()
            mean, low, high = bootstrap_mean(loss, draws)
            full_rows.append(
                {
                    "ablation": task,
                    "group": group,
                    "removed_features": ";".join(removed),
                    "metric": metric,
                    "information_loss_positive_is_full_better": mean,
                    "wine_bootstrap95_low": low,
                    "wine_bootstrap95_high": high,
                    "n_wines": len(wines),
                }
            )
            for wine, full_value, ablated_value, delta in zip(
                wines, full_frame, ablated_frame, loss
            ):
                wine_rows.append(
                    {
                        "ablation": task,
                        "group": group,
                        "removed_features": ";".join(removed),
                        "wine_id": int(wine),
                        "metric": metric,
                        "full_value": full_value,
                        "ablated_value": ablated_value,
                        "information_loss_positive_is_full_better": delta,
                    }
                )
        for loss in ["MAE", "RMSE"]:
            full_time = np.stack(wine_time[loss]["full"])
            ablated_time = np.stack(wine_time[loss]["ablated"])
            result = bootstrap_gain_and_coverage(ablated_time, full_time, draws)
            for t, time_s in enumerate(data.times):
                time_rows.append(
                    {
                        "ablation": task,
                        "group": group,
                        "removed_features": ";".join(removed),
                        "loss": loss,
                        "time_s": float(time_s),
                        "error_full": float(result["augmented"][t]),
                        "error_ablated": float(result["baseline"][t]),
                        "information_loss": float(result["gain"][t]),
                        "loss_ci_low": float(result["gain_ci_low"][t]),
                        "loss_ci_high": float(result["gain_ci_high"][t]),
                        "relative_information_loss": float(result["coverage"][t]),
                    }
                )
            for stage in stage_masks:
                result_stage = bootstrap_gain_and_coverage(
                    np.asarray(stage_error[loss][stage]["ablated"]),
                    np.asarray(stage_error[loss][stage]["full"]),
                    draws,
                )
                stage_rows.append(
                    {
                        "ablation": task,
                        "group": group,
                        "removed_features": ";".join(removed),
                        "loss": loss,
                        "stage": stage,
                        "error_full": float(result_stage["augmented"]),
                        "error_ablated": float(result_stage["baseline"]),
                        "information_loss": float(result_stage["gain"]),
                        "loss_ci_low": float(result_stage["gain_ci_low"]),
                        "loss_ci_high": float(result_stage["gain_ci_high"]),
                        "relative_information_loss": float(result_stage["coverage"]),
                    }
                )
    full_frame = pd.DataFrame(full_rows)
    wine_frame = pd.DataFrame(wine_rows)
    time_frame = pd.DataFrame(time_rows)
    stage_frame = pd.DataFrame(stage_rows)
    if args.mode == "group":
        full_frame.to_csv(ROOT / "tables" / "group_ablation_full_curve.csv", index=False)
        wine_frame.to_csv(ROOT / "source_data" / "group_ablation_wine_level.csv", index=False)
        time_frame.to_csv(ROOT / "tables" / "group_ablation_timewise.csv", index=False)
        stage_frame.to_csv(ROOT / "tables" / "group_ablation_stagewise.csv", index=False)
        rmse = full_frame[full_frame.metric == "full_curve_rmse"]
        selected = rmse.loc[rmse.wine_bootstrap95_low > 0, "group"].tolist()
        report = {
            "clear_loss_rule": config["group_ablation"]["clear_loss_rule"],
            "selected_groups": selected,
            "n_selected_groups": len(selected),
            "compound_followup_allowed": bool(selected),
        }
        (ROOT / "reports" / "group_ablation_selection.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        full_frame.assign(analysis_level="full_curve").to_csv(
            ROOT / "tables" / "compound_ablation_selected_groups.csv", index=False
        )
        wine_frame.to_csv(ROOT / "source_data" / "compound_ablation_wine_level.csv", index=False)
        time_frame.to_csv(ROOT / "source_data" / "compound_ablation_timewise.csv", index=False)
        stage_frame.to_csv(ROOT / "source_data" / "compound_ablation_stagewise.csv", index=False)
    np.savez_compressed(
        ROOT / "source_data" / f"{args.mode}_ablation_oof_predictions.npz", **predictions
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "n_ablations": len(predictions),
                "n_full_rows": len(full_frame),
                "n_time_rows": len(time_frame),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
