
import pandas as pd

from public_common import PACKAGE_ROOT, read_json, restricted_directory
from data_e import CurveDataE, indices_for_wines, load_frozen_dataset

CONFIG_PATH = PACKAGE_ROOT / "code/configs/information_audit.json"


def load_config():
    return read_json(CONFIG_PATH)


def load_batch_g_data():
    return load_frozen_dataset(restricted_directory() / "retraining_dataset.npz")


def load_batch_g_splits():
    return pd.read_csv(PACKAGE_ROOT / "code/configs/audit_wine_folds.csv")


def outer_wines(split, repeat, fold):
    block = split[(split.repeat == repeat) & (split.outer_fold == fold)]
    return block.loc[block.outer_role == "development", "wine_id"].to_numpy(int), block.loc[
        block.outer_role == "test", "wine_id"
    ].to_numpy(int)


def inner_wines(split, repeat, fold):
    block = split[
        (split.repeat == repeat) & (split.outer_fold == fold) & (split.outer_role == "development")
    ]
    return {
        int(k): block.loc[block.inner_validation_fold == k, "wine_id"].to_numpy(int)
        for k in sorted(block.inner_validation_fold.unique())
    }
