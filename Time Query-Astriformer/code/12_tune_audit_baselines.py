import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from public_common import PACKAGE_ROOT, add_audit_path, configure_restricted, read_json, result_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_restricted(args)
    add_audit_path()
    from data_g import load_batch_g_data, load_batch_g_splits
    from data_e import indices_for_wines
    from direct_curve_models import DirectCurveRegressor
    from metrics_v2 import curve_metrics_v2

    candidates = read_json(PACKAGE_ROOT / "code/configs/audit_direct_candidates.json")
    data = load_batch_g_data()
    split = load_batch_g_splits()
    development = split[
        (split.repeat == 0) & (split.outer_fold == 0) & (split.outer_role == "development")
    ]
    rows = []
    for fold in sorted(development.inner_validation_fold.unique()):
        tr = indices_for_wines(
            data, development.loc[development.inner_validation_fold != fold, "wine_id"].to_numpy()
        )
        va = indices_for_wines(
            data, development.loc[development.inner_validation_fold == fold, "wine_id"].to_numpy()
        )
        for i, spec in enumerate(candidates):
            seed = 20263001 + 100 * int(fold) + i
            model = DirectCurveRegressor(
                spec["family"], spec["parameters"], spec["response_components"], seed=seed
            ).fit(data, tr)
            pred = model.predict(data, va)
            rows.append(
                {
                    "inner_fold": int(fold),
                    "candidate": spec["candidate"],
                    "family": spec["family"],
                    "response_components": spec["response_components"],
                    "seed": seed,
                    **curve_metrics_v2(data.curves[va], pred, data.wine[va], data.times),
                }
            )
    scores = pd.DataFrame(rows)
    root = result_root("baseline_tuning")
    scores.to_csv(root / "inner_scores.csv", index=False)
    summary = (
        scores.groupby(["family", "candidate", "response_components"], as_index=False)
        .wine_macro_rmse.mean()
        .sort_values(["family", "wine_macro_rmse"])
    )
    summary.to_csv(root / "inner_summary.csv", index=False)
    summary.groupby("family", as_index=False).first().to_csv(root / "selected.csv", index=False)


if __name__ == "__main__":
    main()
