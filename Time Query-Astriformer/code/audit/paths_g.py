from pathlib import Path
from public_common import result_root

ROOT = result_root("information_audit")
BATCH_E = ROOT
BATCH_D = ROOT
BATCH_A = ROOT
ARCHIVE = ROOT / "unused"

for name in ["models", "reports", "tables", "source_data", "checkpoints", "logs"]:
    (ROOT / name).mkdir(parents=True, exist_ok=True)


def assert_allowed_input(path):
    return Path(path).resolve()


def from_root(path):
    return (ROOT / path).resolve()
