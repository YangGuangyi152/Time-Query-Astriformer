import argparse
from pathlib import Path
import os
import subprocess
import sys

import torch

from public_common import PACKAGE_ROOT, configure_restricted, result_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=[
            "no_assessor_embedding",
            "no_descriptor_context",
            "no_semantic_initialization",
            "local_only",
            "smooth_only",
        ],
        required=True,
    )
    parser.add_argument("--fold", type=int, choices=[0, 2, 4], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--teacher-checkpoint", type=Path)
    args = parser.parse_args()
    configure_restricted(args)
    os.environ["ASTRIFORMER_HYPER_VERSION"] = "0.2.1"
    teacher = result_root("time_query") / "development" / f"repeat0_fold{args.fold}" / "teacher.pth"
    if not teacher.exists():
        checkpoint = args.teacher_checkpoint
        if checkpoint is None and args.fold == 0:
            checkpoint = PACKAGE_ROOT / "models/repeat0_fold0.pt"
        if checkpoint is None:
            parser.error(
                "Train the matching fold with 07_train_time_query.py using the same output directory, "
                "or supply --teacher-checkpoint."
            )
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        config = state["config"]
        if (
            config.get("repeat") != 0
            or config.get("fold") != args.fold
            or "frozen_teacher_state_dict" not in state
        ):
            parser.error("The checkpoint must contain the matching fold's frozen teacher.")
        teacher.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": state["frozen_teacher_state_dict"]}, teacher)
    code = Path(__file__).resolve().parent / "neural/run_minimal_ablation.py"
    subprocess.run(
        [
            sys.executable,
            str(code),
            "--variant",
            args.variant,
            "--fold",
            str(args.fold),
            "--device",
            args.device,
            "--max-epochs",
            str(args.max_epochs),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
