import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from public_common import ModelBundle
from public_common import PACKAGE_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        "--model-dir",
        dest="model_dir",
        type=Path,
        default=PACKAGE_ROOT / "models/repeat0_fold0.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "results/embeddings")
    parser.add_argument("--standardize", action="store_true")
    args = parser.parse_args()
    bundle = ModelBundle(args.model_dir)
    model = bundle.model.teacher if bundle.is_curve else bundle.model
    emb = model.categorical_embeds.weight.detach().cpu().numpy()[2:20]
    x = emb
    if args.standardize:
        from sklearn.preprocessing import StandardScaler

        x = StandardScaler().fit_transform(emb)
    groups = KMeans(n_clusters=4, random_state=3407, n_init="auto").fit_predict(x)
    mapping = pd.DataFrame(
        {"panelist_index": range(18), "panelist_code": [f"P{i+1:02d}" for i in range(18)]}
    )
    meta = mapping.sort_values("panelist_index").reset_index(drop=True)
    meta["cluster"] = groups
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [meta, pd.DataFrame(emb, columns=[f"emb_{i:02d}" for i in range(emb.shape[1])])], axis=1
    ).to_csv(args.output_dir / "panelist_embeddings.csv", index=False)
    rows = []
    for g in sorted(np.unique(groups)):
        ids = np.flatnonzero(groups == g)
        medoid = int(ids[np.argmin(((x[ids] - x[ids].mean(axis=0)) ** 2).sum(axis=1))])
        rows.append({"cluster": int(g), "representative_panelist_index": medoid})
    pd.DataFrame(rows).to_csv(args.output_dir / "cluster_representatives.csv", index=False)


if __name__ == "__main__":
    main()
