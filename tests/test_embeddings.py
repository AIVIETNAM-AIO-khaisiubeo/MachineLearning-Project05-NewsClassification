"""Tests for the embedding model code (task T10). Run with: pytest

A fake encoder stands in for sentence-transformers, so these tests need no
download and no PyTorch.
"""

import pickle

import numpy as np
import pandas as pd

from newsclf.config import ID_COL, TEXT_COL
from newsclf.embeddings import SentenceEmbedder, choose_C, encode_splits


class FakeEncoder:
    """Turns each text into a 4-number vector, counting how many texts it encoded."""

    device = "cpu"
    max_seq_length = 256

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += len(texts)
        return np.array([[len(t), t.count("a"), t.count("e"), 1.0] for t in texts], dtype=np.float32)


def make_splits(ids_per_part):
    return tuple(pd.DataFrame({ID_COL: ids, TEXT_COL: [f"post number {i} about a topic" for i in ids]})
                 for ids in ids_per_part)


def test_embeddings_are_cached_and_redone_when_the_split_changes(tmp_path):
    splits = make_splits([[1, 2, 3], [4], [5, 6]])
    encoder = FakeEncoder()
    first = encode_splits(splits, encoder=encoder, cache_dir=tmp_path, show_progress_bar=False)
    assert encoder.calls == 6
    assert first["train"]["X"].shape == (3, 4) and not first["train"]["from_cache"]

    again = encode_splits(splits, encoder=encoder, cache_dir=tmp_path, show_progress_bar=False)
    assert encoder.calls == 6  # nothing encoded a second time
    assert all(part["from_cache"] for part in again.values())
    assert np.array_equal(first["test"]["X"], again["test"]["X"])

    changed = make_splits([[1, 2, 4], [3], [5, 6]])  # posts 3 and 4 swapped between train and val
    result = encode_splits(changed, encoder=encoder, cache_dir=tmp_path, show_progress_bar=False)
    assert encoder.calls == 6 + 3 + 1  # train and val encoded again, test read from disk
    assert result["test"]["from_cache"] and not result["train"]["from_cache"]


def test_choose_C_returns_a_value_from_the_grid():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(3, 1, (30, 3))])
    y = ["a"] * 30 + ["b"] * 30
    best_C, table = choose_C(X, y, X, y, grid=[0.1, 1.0])
    assert best_C in (0.1, 1.0)
    assert list(table.columns) == ["C", "val_accuracy", "val_macro_f1"]


def test_saved_embedder_does_not_contain_the_encoder():
    step = SentenceEmbedder()
    step._encoder = FakeEncoder()
    restored = pickle.loads(pickle.dumps(step))
    assert restored.model_name == step.model_name
    assert getattr(restored, "_encoder", None) is None  # loaded again on first use
