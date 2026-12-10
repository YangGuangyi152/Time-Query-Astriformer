import argparse
from pathlib import Path
import os
import subprocess
import sys

from public_common import configure_restricted, export_time_query_checkpoint, result_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--fold", type=int, choices=range(7), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--teacher-epochs", type=int, default=800)
    parser.add_argument("--decoder-epochs", type=int, default=250)
    parser.add_argument("--skip-finetune", action="store_true")
    args = parser.parse_args()
    configure_restricted(args)
    os.environ["ASTRIFORMER_HYPER_VERSION"] = (
        "0.2.1" if (args.repeat, args.fold) in {(0, 0), (0, 2), (0, 4)} else "0.3.16"
    )
    code = Path(__file__).resolve().parent / "neural"
    shared = ["--repeat", str(args.repeat), "--fold", str(args.fold), "--device", args.device]
    subprocess.run(
        [
            sys.executable,
            str(code / "train_staged_fold.py"),
            *shared,
            "--teacher-epochs",
            str(args.teacher_epochs),
            "--decoder-epochs",
            str(args.decoder_epochs),
        ],
        check=True,
    )
    if not args.skip_finetune:
        subprocess.run([sys.executable, str(code / "controlled_finetune.py"), *shared], check=True)
    directory = result_root("time_query") / "development" / f"repeat{args.repeat}_fold{args.fold}"
    export_time_query_checkpoint(directory, args.repeat, args.fold, not args.skip_finetune)


if __name__ == "__main__":
    main()
