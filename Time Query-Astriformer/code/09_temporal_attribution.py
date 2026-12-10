import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from public_common import ModelBundle
from public_common import PACKAGE_ROOT, FEATURES, read_chemistry
from public_common import (
    add_neural_path,
    checkpoint_paths,
    configure_restricted,
    load_neural_inputs,
    read_json,
    result_root,
)

COMPOUNDS = [
    "C",
    "EC",
    "GC",
    "EGC",
    "ECG",
    "EGCG",
    "PB1",
    "PB2",
    "GA",
    "CA",
    "FA",
    "p_CA",
    "Q",
    "KF",
    "VL",
]


def residual_prediction(bundle, chemistry, panelists):
    values = []
    times = torch.as_tensor(bundle.preprocessing["times"], device=bundle.device)
    with torch.inference_mode():
        for start in range(0, len(chemistry), 128):
            x = torch.as_tensor(chemistry[start : start + 128], device=bundle.device)
            p = torch.as_tensor(panelists[start : start + 128, None], device=bundle.device)
            _, curve = bundle.model(p, x, times)
            values.append(curve.cpu().numpy() * 10.0)
    return np.concatenate(values).astype(np.float32)


def benjamini_hochberg(values):
    values = np.asarray(values, float)
    order = np.argsort(values)
    adjusted = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def summarize_attribution(wines, attribution, times, output, bootstraps, seed):
    stages = {
        "Formation": (times >= 0) & (times < 10),
        "Peak/hold": (times >= 10) & (times < 20),
        "Late decay": (times >= 20) & (times < 30),
    }
    if any(mask.sum() != 50 for mask in stages.values()):
        raise ValueError("The three attribution windows require 50 observations each.")
    stage_wine = np.stack(
        [attribution[:, :, mask].mean(axis=2) for mask in stages.values()], axis=2
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, len(wines), size=(bootstraps, len(wines)))
    boot = stage_wine[draws].mean(axis=1)
    mean = stage_wine.mean(axis=0)
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    stage_names = list(stages)
    rows, wine_rows, contrasts = [], [], []
    pairs = [(0, 1), (0, 2), (1, 2)]
    for j, compound in enumerate(COMPOUNDS):
        display = "p-CA" if compound == "p_CA" else compound
        for k, stage in enumerate(stage_names):
            rows.append(
                {
                    "compound": display,
                    "stage": stage,
                    "mean_absolute_attribution": mean[j, k],
                    "CI_low": low[j, k],
                    "CI_high": high[j, k],
                    "preferred_stage": stage_names[int(np.argmax(mean[j]))],
                    "n_wines": len(wines),
                    "bootstrap_replicates": bootstraps,
                }
            )
            for i, wine in enumerate(wines):
                wine_rows.append(
                    {
                        "wine_id": int(wine),
                        "compound": display,
                        "stage": stage,
                        "mean_absolute_attribution": stage_wine[i, j, k],
                    }
                )
        for left, right in pairs:
            delta = boot[:, j, right] - boot[:, j, left]
            p = max(
                2.0 * min(float(np.mean(delta <= 0)), float(np.mean(delta >= 0))), 1.0 / bootstraps
            )
            contrasts.append(
                {
                    "compound": display,
                    "contrast": f"{stage_names[right]} minus {stage_names[left]}",
                    "difference": mean[j, right] - mean[j, left],
                    "CI_low": float(np.quantile(delta, 0.025)),
                    "CI_high": float(np.quantile(delta, 0.975)),
                    "bootstrap_two_sided_p": p,
                }
            )
    pd.DataFrame(rows).to_csv(output / "stage_summary.csv", index=False)
    pd.DataFrame(wine_rows).to_csv(output / "wine_stage_attribution.csv", index=False)
    contrasts = pd.DataFrame(contrasts)
    contrasts["BH_q"] = benjamini_hochberg(contrasts.bootstrap_two_sided_p.to_numpy())
    contrasts.to_csv(output / "stage_contrasts.csv", index=False)
    pd.DataFrame(
        [
            {
                "compound": "p-CA" if compound == "p_CA" else compound,
                "time_s": float(t),
                "mean_absolute_attribution": float(attribution[:, j, k].mean()),
            }
            for j, compound in enumerate(COMPOUNDS)
            for k, t in enumerate(times)
        ]
    ).to_csv(output / "temporal_attribution.csv", index=False)
    totals = attribution.mean(axis=1)
    total_boot = totals[draws].mean(axis=1)
    pd.DataFrame(
        {
            "time_s": times,
            "mean_across_compounds": totals.mean(axis=0),
            "CI_low": np.quantile(total_boot, 0.025, axis=0),
            "CI_high": np.quantile(total_boot, 0.975, axis=0),
            "n_wines": len(wines),
        }
    ).to_csv(output / "overall_timecourse.csv", index=False)
    overall_boot = boot.mean(axis=1)
    overall = stage_wine.mean(axis=1).mean(axis=0)
    pd.DataFrame(
        [
            {
                "stage": stage,
                "mean_across_compounds": overall[k],
                "CI_low": float(np.quantile(overall_boot[:, k], 0.025)),
                "CI_high": float(np.quantile(overall_boot[:, k], 0.975)),
                "n_wines": len(wines),
                "bootstrap_replicates": bootstraps,
            }
            for k, stage in enumerate(stage_names)
        ]
    ).to_csv(output / "overall_stage_summary.csv", index=False)
    overall_contrasts = []
    for left, right in pairs:
        delta = overall_boot[:, right] - overall_boot[:, left]
        p = max(2.0 * min(float(np.mean(delta <= 0)), float(np.mean(delta >= 0))), 1.0 / bootstraps)
        overall_contrasts.append(
            {
                "contrast": f"{stage_names[right]} minus {stage_names[left]}",
                "difference": overall[right] - overall[left],
                "CI_low": float(np.quantile(delta, 0.025)),
                "CI_high": float(np.quantile(delta, 0.975)),
                "bootstrap_two_sided_p": p,
            }
        )
    overall_contrasts = pd.DataFrame(overall_contrasts)
    overall_contrasts["BH_q"] = benjamini_hochberg(
        overall_contrasts.bootstrap_two_sided_p.to_numpy()
    )
    overall_contrasts.to_csv(output / "overall_stage_contrasts.csv", index=False)


def out_of_fold(args, paths):
    configure_restricted(args)
    add_neural_path()
    import core_model as core

    cfg = read_json(PACKAGE_ROOT / "code/configs/time_query.json")
    data = load_neural_inputs(cfg)
    wines = np.sort(np.unique(data["wine"][data["eligible"]]))
    lookup = {wine: i for i, wine in enumerate(wines)}
    times = data["times"]
    repeated = np.full((3, len(wines), len(COMPOUNDS), len(times)), np.nan, dtype=np.float32)
    for repeat in range(3):
        for fold in range(7):
            _, _, test, _, _, _ = core.fold_contract(cfg, data, repeat, fold)
            bundle = ModelBundle(paths[repeat, fold], args.device)
            x = data["chemistry"][test].copy()
            x -= bundle.preprocessing["x_mean"]
            x /= bundle.preprocessing["x_scale"]
            panelists = data["panelist"][test]
            base = residual_prediction(bundle, x, panelists)
            signed = np.empty((len(test), len(COMPOUNDS), len(times)), dtype=np.float32)
            for j, compound in enumerate(COMPOUNDS):
                changed = x.copy()
                changed[:, FEATURES.index(compound)] = 0.0
                signed[:, j] = base - residual_prediction(bundle, changed, panelists)
            for wine in np.unique(data["wine"][test]):
                mask = data["wine"][test] == wine
                repeated[repeat, lookup[wine]] = np.abs(signed[mask]).mean(axis=0)
            print(f"Completed repeat {repeat}, fold {fold}", flush=True)
    if not np.isfinite(repeated).all():
        raise ValueError("Attribution requires every development wine in all three repeats.")
    attribution = repeated.mean(axis=0).astype(np.float64)
    output = result_root("temporal_attribution")
    np.savez_compressed(
        output / "wine_level_attribution.npz",
        wine_attribution=attribution.astype(np.float32),
        wine_ids=wines,
        compounds=np.asarray(COMPOUNDS),
        times=times,
    )
    summarize_attribution(wines, attribution, times, output, args.bootstrap, args.seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        "--model-dir",
        dest="model_dir",
        type=Path,
        default=PACKAGE_ROOT / "models/Time_Query_Astriformer.pt",
    )
    parser.add_argument("--input", type=Path, default=PACKAGE_ROOT / "data/phenolics.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=PACKAGE_ROOT / "results/temporal_attribution"
    )
    parser.add_argument("--panelist-index", type=int, default=0)
    parser.add_argument("--oof", action="store_true")
    parser.add_argument("--restricted-dir", type=Path)
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.oof:
        if args.restricted_dir is None or args.checkpoints_dir is None:
            parser.error("--oof requires --restricted-dir and --checkpoints-dir.")
        if args.bootstrap <= 0:
            parser.error("--bootstrap must be positive.")
        try:
            paths = checkpoint_paths(args.checkpoints_dir)
        except FileNotFoundError as error:
            parser.error(str(error))
        out_of_fold(args, paths)
        return
    model = ModelBundle(args.model_dir, args.device)
    if not model.is_curve:
        raise ValueError("A Time Query model is required.")
    frame, x = read_chemistry(args.input)
    panelist = np.full(len(x), args.panelist_index)
    base = model.predict(x, panelist)["curves"]
    time = model.preprocessing["times"]
    rows = []
    stages = {
        "formation": (time >= 0) & (time < 10),
        "peak_hold": (time >= 10) & (time < 20),
        "late_decay": (time >= 20) & (time < 30),
    }
    for j, feature in enumerate(FEATURES):
        altered = x.copy()
        altered[:, j] = model.preprocessing["x_mean"][j]
        change = base - model.predict(altered, panelist)["curves"]
        for stage, mask in stages.items():
            for i, wine in enumerate(frame.wine_id):
                rows.append(
                    {
                        "wine_id": wine,
                        "panelist_index": args.panelist_index,
                        "compound": feature,
                        "stage": stage,
                        "mean_absolute_change": float(np.mean(np.abs(change[i, mask]))),
                    }
                )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "temporal_attribution.csv", index=False)


if __name__ == "__main__":
    main()
