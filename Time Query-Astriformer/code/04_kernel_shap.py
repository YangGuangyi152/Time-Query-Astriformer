import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans

from public_common import ModelBundle
from public_common import PACKAGE_ROOT, DESCRIPTORS, read_chemistry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        "--model-dir",
        dest="model_dir",
        type=Path,
        default=PACKAGE_ROOT / "models/repeat0_fold0.pt",
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "results/shap")
    parser.add_argument("--nsamples", type=int, default=300)
    parser.add_argument("--max-eval", type=int)
    parser.add_argument("--cluster", type=int)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    bundle = ModelBundle(args.model_dir)
    input_path = args.input or PACKAGE_ROOT / "data/phenolics.csv"
    _, chemistry = read_chemistry(input_path)
    background = read_chemistry(args.background)[1] if args.background else chemistry
    if len(background) > 80:
        background = background[
            np.random.default_rng(args.seed).choice(len(background), 80, replace=False)
        ]
    embeddings = bundle.model.teacher.categorical_embeds.weight.detach().cpu().numpy()[2:20]
    groups = KMeans(n_clusters=4, random_state=args.seed, n_init="auto").fit_predict(embeddings)
    rows = []
    for g in sorted(np.unique(groups)):
        if args.cluster is not None and int(g) != args.cluster:
            continue
        indices = np.flatnonzero(groups == g)
        values = embeddings[indices]
        panelist = int(indices[np.argmin(((values - values.mean(axis=0)) ** 2).sum(axis=1))])
        evaluation = chemistry[: args.max_eval] if args.max_eval is not None else chemistry

        def predict(values):
            unique, inverse = np.unique(
                np.asarray(values, dtype=np.float32), axis=0, return_inverse=True
            )
            prediction = bundle.predict(
                unique,
                np.full(len(unique), panelist),
                raw_descriptors=False,
                batch_size=512,
                include_curves=False,
            )["descriptors"]
            return prediction[inverse]

        explainer = shap.KernelExplainer(predict, background)
        attribution = explainer.shap_values(evaluation, nsamples=args.nsamples, silent=True)
        if isinstance(attribution, list):
            attribution = np.stack(attribution, axis=-1)
        elif hasattr(attribution, "values"):
            attribution = attribution.values
        importance = np.mean(np.abs(attribution), axis=0)
        for j, feature in enumerate(bundle.config["feature_names"]):
            for k, descriptor in enumerate(DESCRIPTORS):
                rows.append(
                    {
                        "cluster": int(g),
                        "descriptor": descriptor,
                        "feature": feature,
                        "mean_abs_shap": float(importance[j, k]),
                    }
                )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "shap_importance.csv", index=False)


if __name__ == "__main__":
    main()
