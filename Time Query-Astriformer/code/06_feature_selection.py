import argparse
from pathlib import Path
import subprocess
import sys

from public_common import configure_restricted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--analysis", choices=["group", "compound", "minimal"], required=True)
    args = parser.parse_args()
    configure_restricted(args)
    code = Path(__file__).resolve().parent / "audit"
    if args.analysis == "minimal":
        command = [sys.executable, str(code / "select_minimal_panel.py")]
    else:
        command = [sys.executable, str(code / "run_feature_ablations.py"), "--mode", args.analysis]
    subprocess.run(command, check=True)
    summary = (
        "summarize_minimal_panel.py"
        if args.analysis == "minimal"
        else "summarize_feature_ablations.py"
    )
    command = [sys.executable, str(code / summary)]
    if args.analysis != "minimal":
        command += ["--mode", args.analysis]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
