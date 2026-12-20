"""Stratified train/validation/test split (task T6).

    from newsclf.split import make_stratified_split

    train, val, test = make_stratified_split(clean)   # 70 / 15 / 15 %

The split is stratified by `newsgroup` (T4, reports/cleaning_decisions.md section 3).
Every newsgroup belongs to exactly one topic group, so this also keeps the
`topic_group` shares the same in all three parts. scripts/make_dataset.py calls
this function once and saves the post_id lists to data/splits/; every model then
reads the same lists through newsclf.data.load_splits().
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from newsclf.config import SEED, TARGET_20


def make_stratified_split(
    clean_data: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the cleaned posts into (train, val, test), stratified by newsgroup."""
    test_val_size = test_size + val_size

    # First split: train against "the rest" (validation + test together)
    train_data, test_val_data = train_test_split(
        clean_data,
        test_size=test_val_size,
        stratify=clean_data[TARGET_20],
        random_state=random_state,
    )

    # Second split: "the rest" into validation and test
    test_share_of_rest = test_size / test_val_size
    val_data, test_data = train_test_split(
        test_val_data,
        test_size=test_share_of_rest,
        stratify=test_val_data[TARGET_20],
        random_state=random_state,
    )

    return train_data, val_data, test_data
