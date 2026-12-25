"""Train and evaluate modern model A, sentence embeddings + Logistic Regression (T10).

Needs the deep learning packages:  pip install -r requirements-dl.txt
Run from the repository root:

    python scripts/train_embeddings.py              # reuse saved embeddings when the split is unchanged
    python scripts/train_embeddings.py --no-cache   # encode every post again (e.g. to re-measure the time)

Writes
    data/processed/embeddings_all_minilm_l6_v2_<train|val|test>.npy (+ .json)   embeddings (not in git)
    reports/results/minilm_embeddings_logistic_regression_<task>_test.json     scores and times (in git)
    models/embed_minilm_logreg_<6|20>.joblib (+ .json)   trained pipelines, saved with save_model (T12, not in git)

The first run downloads the encoder (about 90 MB) and encodes all 18,143 posts,
which takes a few minutes on a laptop CPU and well under a minute on a GPU.
"""

import sys 
from unittest.mock import MagicMock # Giả lập module lzma để lừa Python vượt qua bước import 
sys.modules["lzma"] = MagicMock() # Sau đó mới import các thư viện transformer / datasets import datasets from transformers import AutoModel, AutoTokenizer

import argparse

from newsclf.config import ROOT_DIR, set_seed
from newsclf.data import load_splits
from newsclf.embeddings import EMBEDDING_MODEL, MODEL_KEY, encode_splits, train_and_evaluate_embeddings
from newsclf.evaluate import results_table
from newsclf.model_io import save_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-cache", action="store_true", help="encode all posts again instead of reading them from disk")
    args = parser.parse_args()

    set_seed()
    splits = load_splits()
    train, val, test = splits
    print(f"Split: {len(train):,} train / {len(val):,} val / {len(test):,} test posts\n")

    embeddings = encode_splits(splits, EMBEDDING_MODEL, use_cache=not args.no_cache)
    for name, part in embeddings.items():
        print(f"  {name:5s} {part['X'].shape}, encoded in {part['encode_time_sec']:.1f} s on {part['device']}")
    print()

    for number_of_classes in [6, 20]:
        print(f"Embeddings + Logistic Regression, {number_of_classes} classes:")
        pipeline, results = train_and_evaluate_embeddings(number_of_classes, splits, embeddings)
        path = save_model(pipeline, MODEL_KEY, number_of_classes, results)
        print(f"  best C on validation = {results['best_C']:g}")
        print(f"  accuracy {results['accuracy']:.4f}, macro-F1 {results['macro_f1']:.4f}, "
              f"classifier trained in {results['train_time_sec']:.1f} s -> {path.relative_to(ROOT_DIR)}\n")

    print(results_table().to_string(index=False))


if __name__ == "__main__":
    main()
