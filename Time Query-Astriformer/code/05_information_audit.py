import argparse
from pathlib import Path

import torch
import numpy as np

from public_common import PACKAGE_ROOT, add_audit_path, configure_restricted, read_json, result_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, choices=[0, 1, 2])
    parser.add_argument("--fold", type=int, choices=range(7))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--structured-only", action="store_true")
    args = parser.parse_args()
    configure_restricted(args)
    add_audit_path()
    from data_g import load_batch_g_data, load_batch_g_splits, outer_wines
    from data_e import indices_for_wines
    from direct_curve_models import DirectCurveRegressor
    from structured_timequery import StructuredTimeQueryRegressor

    data = load_batch_g_data()
    splits = load_batch_g_splits()
    cfg = read_json(PACKAGE_ROOT / "code/configs/audit_models.json")
    root = result_root("information_audit")
    (root / "models").mkdir(exist_ok=True)
    (root / "source_data").mkdir(exist_ok=True)
    import joblib

    runs = [
        (r, f)
        for r in range(3)
        for f in range(7)
        if (args.repeat is None or r == args.repeat) and (args.fold is None or f == args.fold)
    ]
    for repeat, fold in runs:
        train_wines, test_wines = outer_wines(splits, repeat, fold)
        tr = indices_for_wines(data, train_wines)
        te = indices_for_wines(data, test_wines)
        model = StructuredTimeQueryRegressor(device=args.device).fit(
            data, tr, seed_offset=100 * repeat + fold
        )
        comp = model.predict_components(data, te)
        payload = {k: comp[k] for k in comp}
        payload.update({"indices": te, "observed": data.curves[te]})
        direct_models = {}
        if not args.structured_only:
            for family in ["PLS", "RF", "XGBoost"]:
                spec = cfg["direct_models"][family]
                direct = DirectCurveRegressor(
                    family,
                    spec["model"],
                    spec["response_components"],
                    seed=20264001 + 100 * repeat + fold,
                ).fit(data, tr)
                payload[f"Direct_{family}"] = direct.predict(data, te)
                direct_models[family] = direct
        np.savez_compressed(
            root / "source_data" / f"fold_predictions_repeat{repeat}_fold{fold}.npz", **payload
        )
        torch.save(
            {
                "state_dicts": [m.state_dict() for m, _, _, _ in model.members_],
                "seed_records": [
                    {"seed_base": int(s0), "seed_used": int(s)} for _, _, s0, s in model.members_
                ],
            },
            root / "models" / f"structured_repeat{repeat}_fold{fold}.pth",
        )
        joblib.dump(
            [p for _, p, _, _ in model.members_],
            root / "models" / f"structured_prepared_repeat{repeat}_fold{fold}.joblib",
        )
        if direct_models:
            joblib.dump(
                {"models": direct_models},
                root / "models" / f"direct_models_repeat{repeat}_fold{fold}.joblib",
            )
    paths = [
        root / "source_data" / f"fold_predictions_repeat{r}_fold{f}.npz"
        for r in range(3)
        for f in range(7)
    ]
    if all(p.exists() for p in paths) and not args.structured_only:
        keys = {
            "Structured_TimeQuery": "total",
            "Structured_assessor_main": "assessor_main",
            "Structured_shared_chemistry": "shared_chemistry",
            "Structured_centered_interaction": "centered_interaction",
            "Direct_PLS": "Direct_PLS",
            "Direct_RF": "Direct_RF",
            "Direct_XGBoost": "Direct_XGBoost",
        }
        combined = {
            k: np.full((3, len(data.curves), len(data.times)), np.nan, np.float32) for k in keys
        }
        for r in range(3):
            for f in range(7):
                z = np.load(
                    root / "source_data" / f"fold_predictions_repeat{r}_fold{f}.npz",
                    allow_pickle=False,
                )
                for k, source in keys.items():
                    combined[k][r, z["indices"]] = z[source]
        if any(np.isnan(x).any() for x in combined.values()):
            raise RuntimeError("Incomplete outer predictions")
        np.savez_compressed(root / "source_data/frozen_outer_predictions.npz", **combined)
        import subprocess, sys

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "audit/extract_hierarchy_and_information.py"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
