import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from public_common import ModelBundle
from public_common import (
    PACKAGE_ROOT,
    DESCRIPTORS,
    add_neural_path,
    configure_restricted,
    load_neural_inputs,
    read_json,
    result_root,
    checkpoint_paths,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    try:
        checkpoints = checkpoint_paths(args.checkpoints_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    configure_restricted(args)
    add_neural_path()
    import core_model as core
    from trajectory_metrics import extract_descriptors, ccc, stage_masks

    cfg = read_json(PACKAGE_ROOT / "code/configs/time_query.json")
    data = load_neural_inputs(cfg)
    n = len(data["curves"])
    heads = np.full((3, n, 6), np.nan)
    reconstructed = np.full_like(heads, np.nan)
    metric_rows = []
    for repeat in range(3):
        for fold in range(7):
            _, _, test, _, _, _ = core.fold_contract(cfg, data, repeat, fold)
            bundle = ModelBundle(checkpoints[repeat, fold])
            output = bundle.predict(data["chemistry"][test], data["panelist"][test])
            heads[repeat, test] = output["descriptors"]
            reconstructed[repeat, test] = extract_descriptors(output["curves"], data["times"])
            for stage, mask in stage_masks(data["times"]).items():
                error = output["curves"][:, mask] - data["curves"][test][:, mask]
                rmse = np.sqrt(np.mean(error**2, axis=1))
                for wine in sorted(np.unique(data["wine"][test])):
                    select = data["wine"][test] == wine
                    metric_rows.append(
                        {
                            "repeat": repeat,
                            "fold": fold,
                            "wine_id": int(wine),
                            "stage": stage,
                            "rmse": float(np.mean(rmse[select])),
                        }
                    )
    root = result_root("evaluation")
    wine_repeat = pd.DataFrame(metric_rows)
    wine_repeat.to_csv(root / "wine_repeat_rmse.csv", index=False)
    wine = wine_repeat.groupby(["wine_id", "stage"], as_index=False).rmse.mean()
    wine.to_csv(root / "wine_rmse.csv", index=False)
    rng = np.random.default_rng(20260816)
    summary = []
    for stage, group in wine.groupby("stage"):
        values = group.sort_values("wine_id").rmse.to_numpy()
        draws = rng.integers(0, len(values), size=(args.bootstrap, len(values)))
        boot = values[draws].mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        summary.append(
            {
                "stage": stage,
                "wine_macro_rmse": values.mean(),
                "lower_95": low,
                "upper_95": high,
                "bootstrap": args.bootstrap,
            }
        )
    pd.DataFrame(summary).to_csv(root / "performance_summary.csv", index=False)
    eligible = np.flatnonzero(data["eligible"])
    h = heads[:, eligible].mean(axis=0)
    c = reconstructed[:, eligible].mean(axis=0)
    observed = data["descriptors"][eligible]
    wine_ids = data["wine"][eligible]
    unique_wines = np.unique(wine_ids)
    chunks = [np.flatnonzero(wine_ids == w) for w in unique_wines]
    rng = np.random.default_rng(20260917)
    rows = []
    for j, name in enumerate(DESCRIPTORS):
        error = h[:, j] - c[:, j]
        sd = observed[:, j].std(ddof=1)
        mae = np.mean([np.mean(np.abs(error[idx])) for idx in chunks])
        bias = np.mean([np.mean(error[idx]) for idx in chunks])
        boot = []
        for _ in range(args.bootstrap):
            selected = rng.integers(0, len(chunks), size=len(chunks))
            idx = np.concatenate([chunks[i] for i in selected])
            boot.append(ccc(h[idx, j], c[idx, j]))
        low, high = np.quantile(boot, [0.025, 0.975])
        rows.append(
            {
                "descriptor": name,
                "CCC": ccc(h[:, j], c[:, j]),
                "CCC_lower_95": low,
                "CCC_upper_95": high,
                "wine_macro_MAE": mae,
                "wine_macro_nMAE": mae / sd,
                "wine_macro_bias": bias,
                "observed_sd": sd,
                "bootstrap": args.bootstrap,
            }
        )
    pd.DataFrame(rows).to_csv(root / "descriptor_trajectory_consistency.csv", index=False)


if __name__ == "__main__":
    main()
