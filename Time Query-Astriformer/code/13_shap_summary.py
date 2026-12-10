import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from public_common import PACKAGE_ROOT, DESCRIPTORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=PACKAGE_ROOT / "results/shap/shap_importance.csv"
    )
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "results/shap_summary")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    frame["rank"] = frame.groupby(["cluster", "descriptor"]).mean_abs_shap.rank(
        ascending=False, method="average"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "importance_and_ranks.csv", index=False)
    correlations = []
    for descriptor in DESCRIPTORS:
        block = frame[frame.descriptor == descriptor].pivot(
            index="feature", columns="cluster", values="rank"
        )
        if len(block.columns) < 2:
            continue
        correlation = block.corr(method="spearman")
        correlation.to_csv(args.output_dir / f"rank_correlation_{descriptor}.csv")
        correlations.append(correlation.to_numpy())
    if correlations:
        pd.DataFrame(
            np.mean(correlations, axis=0), index=correlation.index, columns=correlation.columns
        ).to_csv(args.output_dir / "rank_correlation_macro.csv")


if __name__ == "__main__":
    main()
