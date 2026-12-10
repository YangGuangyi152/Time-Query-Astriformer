import argparse
from dataclasses import fields
from pathlib import Path

from public_common import (
    PACKAGE_ROOT,
    add_neural_path,
    configure_restricted,
    restricted_directory,
    result_root,
    read_json,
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
    from descriptor_utils import Config
    from descriptor_train import _train_transformer_one_run

    cfg = read_json(PACKAGE_ROOT / "code/configs/descriptor_reference.json")
    allowed = {f.name for f in fields(Config)}
    cfg = {k: v for k, v in cfg.items() if k in allowed}
    output = result_root("six_descriptor")
    cfg.update(
        {
            "run_name": "descriptor_reference",
            "data_path": str(restricted_directory() / "descriptor_table.csv"),
            "out_dir": str(output),
            "results_csv": str(output / "metrics.csv"),
            "device": args.device,
        }
    )
    _train_transformer_one_run(Config(**cfg))


if __name__ == "__main__":
    main()
