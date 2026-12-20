"""Saving and loading the train/validation/test split (task T6).

    from newsclf.data import load_splits

    train, val, test = load_splits()

Every model gets its data from load_splits(), so all models are trained and
tested on exactly the same posts. Only the post_id lists are stored in
data/splits/; the texts and labels come from data/processed/clean.csv.
"""

import pandas as pd

from newsclf.config import CLEAN_DATA_PATH, ID_COL, SPLITS_DIR

SPLIT_NAMES = ["train", "val", "test"]


def split_path(name: str):
    """data/splits/train_ids.csv, val_ids.csv or test_ids.csv."""
    return SPLITS_DIR / f"{name}_ids.csv"


def save_split_ids(train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
    """Save the post_id column of each part to data/splits/<name>_ids.csv."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in zip(SPLIT_NAMES, [train_data, val_data, test_data]):
        # lineterminator="\n": the same file bytes on Windows, macOS and Linux
        part[[ID_COL]].to_csv(split_path(name), index=False, lineterminator="\n")


def load_split_ids() -> dict[str, pd.Series]:
    """The post_id lists, as {"train": ..., "val": ..., "test": ...}."""
    return {name: pd.read_csv(split_path(name))[ID_COL] for name in SPLIT_NAMES}


def check_no_overlap(ids: dict[str, pd.Series]) -> None:
    """Stop with an error if a post is in two parts, or twice in one part (data leakage)."""
    for name, part_ids in ids.items():
        if part_ids.duplicated().any():
            raise ValueError(f"{name}_ids.csv contains the same post_id more than once")
    names = list(ids)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = set(ids[first]) & set(ids[second])
            if shared:
                raise ValueError(f"{len(shared)} post_ids are in both {first} and {second}")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) with the columns post_id, text, newsgroup, topic_group.

    keep_default_na=False keeps a text such as "NA" as text instead of turning it
    into a missing value (the same setting scripts/make_dataset.py uses).
    """
    ids = load_split_ids()
    check_no_overlap(ids)
    clean = pd.read_csv(CLEAN_DATA_PATH, keep_default_na=False).set_index(ID_COL)
    train, val, test = (clean.loc[ids[name]].reset_index() for name in SPLIT_NAMES)
    return train, val, test
