import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from public_common import (
    PACKAGE_ROOT,
    add_neural_path,
    configure_restricted,
    load_neural_inputs,
    read_json,
    result_root,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--fold", type=int, choices=range(7), required=True)
    parser.add_argument("--family", choices=["PLS", "RF", "XGB", "MLP"], required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    configure_restricted(args)
    add_neural_path()
    import core_model as core
    from baseline_models import direct_input, scalar_predictions, curve_prediction

    cfg = read_json(PACKAGE_ROOT / "code/configs/time_query.json")
    data = load_neural_inputs(cfg)
    fit, _, test, _, _, _ = core.fold_contract(cfg, data, args.repeat, args.fold)
    x = direct_input(data)
    seed = 3407 + 100 * args.repeat + args.fold
    descriptor = scalar_predictions(
        args.family, x[fit], data["descriptors"][fit], x[test], seed, torch.device(args.device)
    )
    curve = curve_prediction(
        args.family, x[fit], data["curves"][fit], x[test], seed, torch.device(args.device)
    )
    output = result_root("baseline_models")
    np.savez_compressed(
        output / f"{args.family}_repeat{args.repeat}_fold{args.fold}.npz",
        indices=test,
        descriptor_predictions=descriptor,
        curve_predictions=curve,
    )


if __name__ == "__main__":
    main()
