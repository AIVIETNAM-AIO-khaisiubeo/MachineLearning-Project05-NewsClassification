"""Tests for the train/validation/test split (task T6). Run with: pytest

These would have caught the T8/T9 bug where the test set was the training set.
"""

import pandas as pd
import pytest

from newsclf import config
from newsclf.data import check_no_overlap, load_splits
from newsclf.split import make_stratified_split

needs_split = pytest.mark.skipif(
    not (config.CLEAN_DATA_PATH.exists() and (config.SPLITS_DIR / "train_ids.csv").exists()),
    reason="run scripts/make_dataset.py first",
)


@needs_split
def test_parts_do_not_overlap_and_cover_every_post():
    train, val, test = load_splits()
    clean = pd.read_csv(config.CLEAN_DATA_PATH, keep_default_na=False)
    ids = [set(part[config.ID_COL]) for part in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert ids[0] | ids[1] | ids[2] == set(clean[config.ID_COL])


@needs_split
def test_split_sizes_are_70_15_15():
    train, val, test = load_splits()
    total = len(train) + len(val) + len(test)
    assert abs(len(train) / total - 0.70) < 0.01
    assert abs(len(val) / total - 0.15) < 0.01
    assert abs(len(test) / total - 0.15) < 0.01


@needs_split
def test_every_newsgroup_has_the_same_share_in_every_part():
    train, val, test = load_splits()
    shares = pd.DataFrame({name: part[config.TARGET_20].value_counts(normalize=True)
                           for name, part in [("train", train), ("val", val), ("test", test)]})
    assert shares.notna().all().all(), "a newsgroup is missing from one part"
    assert (shares.max(axis=1) - shares.min(axis=1)).max() < 0.002  # less than 0.2 percentage points


def test_split_is_repeatable():
    data = pd.DataFrame({config.ID_COL: range(200), config.TARGET_20: ["a", "b", "c", "d"] * 50})
    first = make_stratified_split(data)
    second = make_stratified_split(data)
    for a, b in zip(first, second):
        assert list(a[config.ID_COL]) == list(b[config.ID_COL])


def test_overlap_check_stops_leakage():
    with pytest.raises(ValueError):
        check_no_overlap({"train": pd.Series([1, 2, 3]), "test": pd.Series([3, 4])})
