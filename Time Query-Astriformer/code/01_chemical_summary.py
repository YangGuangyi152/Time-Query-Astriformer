import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from public_common import PACKAGE_ROOT, FEATURES, read_chemistry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=PACKAGE_ROOT / "data/phenolics.csv")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "results/chemistry")
    args = parser.parse_args()
    frame, x = read_chemistry(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame[FEATURES].describe().T.to_csv(
        args.output_dir / "phenolic_summary.csv", index_label="compound"
    )
    frame[FEATURES].corr(method="spearman").to_csv(
        args.output_dir / "phenolic_spearman.csv", index_label="compound"
    )
    frame[FEATURES].corr(method="pearson").to_csv(
        args.output_dir / "phenolic_pearson.csv", index_label="compound"
    )
    rows = []
    rho = frame[FEATURES].corr(method="spearman")
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1 :]:
            rows.append({"compound_a": a, "compound_b": b, "spearman_rho": rho.loc[a, b]})
    pd.DataFrame(rows).to_csv(args.output_dir / "phenolic_pairs.csv", index=False)


if __name__ == "__main__":
    main()
