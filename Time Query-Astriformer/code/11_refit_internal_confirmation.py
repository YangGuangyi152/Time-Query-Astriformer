import argparse
from pathlib import Path

import numpy as np
import torch

from public_common import (
    PACKAGE_ROOT,
    add_neural_path,
    configure_restricted,
    load_neural_inputs,
    read_json,
    result_root,
    save_checkpoint,
    INPUT_DIVISORS,
    FEATURES,
    DESCRIPTORS,
)
from public_common import set_version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    configure_restricted(args)
    set_version("0.2.1")
    add_neural_path()
    import train_staged_fold as staged
    from refit_functions import fixed_teacher, fixed_decoder

    cfg = read_json(PACKAGE_ROOT / "code/configs/time_query.json")
    data = load_neural_inputs(cfg)
    fit = np.flatnonzero(data["eligible"])
    locked = np.flatnonzero(~data["eligible"])
    x, y, xs, ys = staged.O.prepare_fold(data, fit)
    device = torch.device(args.device)
    teacher, teacher_history = fixed_teacher(cfg, data, x, y, fit, device, 800, 20261001)
    model, prior, decoder_history = fixed_decoder(
        cfg, data, x, y, teacher, fit, device, 29, 20261002
    )
    output = result_root("internal_confirmation")
    preprocessing = {
        "x_mean": xs.mean_,
        "x_scale": xs.scale_,
        "descriptor_min": ys.data_min_,
        "descriptor_max": ys.data_max_,
        "panelist_prior": prior,
        "times": data["times"],
    }
    config = {
        "model_type": "time_query_astriformer",
        "architecture": cfg["model"],
        "hyper_connections_version": "0.2.1",
        "adapter_width": 96,
        "feature_names": FEATURES,
        "descriptor_names": DESCRIPTORS,
        "input_divisors": INPUT_DIVISORS.tolist(),
        "held_out_wines": cfg["locked_wines_excluded_from_all_analysis"],
        "fitting_wines": np.unique(data["wine"][fit]).astype(int).tolist(),
        "teacher_seed": 20261001,
        "decoder_seed": 20261002,
        "teacher_epochs": 800,
        "decoder_epochs": 29,
    }
    save_checkpoint(output / "Time_Query_Astriformer.pt", model.state_dict(), preprocessing, config)
    prediction = staged.predict_curve(model, data, x, locked, prior, device)
    np.savez_compressed(output / "predictions.npz", indices=locked, predicted=prediction)
    teacher_history.to_csv(output / "teacher_history.csv", index=False)
    decoder_history.to_csv(output / "decoder_history.csv", index=False)


if __name__ == "__main__":
    main()
