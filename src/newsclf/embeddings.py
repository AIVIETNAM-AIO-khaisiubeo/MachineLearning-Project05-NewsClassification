"""Modern model A (task T10): sentence embeddings + Logistic Regression.

    from newsclf.embeddings import encode_splits, train_and_evaluate_embeddings

    splits = load_splits()                      # the same split as the TF-IDF models
    embeddings = encode_splits(splits)          # slow the first time, then read from disk
    pipeline, results = train_and_evaluate_embeddings(20, splits, embeddings)

How the model works
1. A pretrained sentence-transformers model (all-MiniLM-L6-v2) turns each post into
   384 numbers, its embedding. Posts with a similar meaning get similar embeddings,
   even when they use different words. The encoder is used as it is: it is NOT
   trained on our posts, so it cannot learn anything from the test set.
2. Encoding is the slow step (minutes on a CPU), so the embeddings of each part of
   the split are saved once to data/processed/embeddings_<model>_<part>.npy (not in
   git). A small .json file next to each one records which posts it holds, so the
   embeddings are made again automatically when the split changes.
3. A Logistic Regression is trained on the training embeddings. Its regularisation
   strength C is chosen on the validation part, then the model is evaluated once on
   the test part, for the 6-class and the 20-class task.

The saved model (models/embed_minilm_logreg_<6|20>.joblib) is one scikit-learn
Pipeline, SentenceEmbedder -> LogisticRegression, so it takes raw text exactly
like the TF-IDF pipelines: pipeline.predict(["my post ..."]), pipeline.predict_proba(...).
The joblib file holds only the classifier weights and the encoder name; the encoder
is loaded from the Hugging Face cache on first use.
"""

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from newsclf.classical import target_column
from newsclf.config import ID_COL, PROCESSED_DIR, SEED, TEXT_COL
from newsclf.data import SPLIT_NAMES, load_splits
from newsclf.evaluate import evaluate_model, file_safe, save_evaluation_report

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# A small, fast general-purpose model: 6 layers, 22 million parameters, 384-number
# embeddings. It reads at most 256 word pieces of each post and ignores the rest.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = "MiniLM embeddings + Logistic Regression"  # name in the results table
MODEL_KEY = "embed_minilm_logreg"  # file names in models/
BATCH_SIZE = 64

# Values of C tried on the validation part (larger C = weaker regularisation).
# Each fit takes about a second on the saved embeddings, so a fine grid is cheap.
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def load_encoder(model_name: str = EMBEDDING_MODEL, device: str | None = None):
    """Load a sentence-transformers model (downloaded once, about 90 MB, then cached).

    device=None picks a GPU (CUDA or Apple MPS) if there is one, otherwise the CPU.
    """
    from sentence_transformers import SentenceTransformer  # imported here: needs requirements-dl.txt

    return SentenceTransformer(model_name, device=device)


def encode_texts(texts, encoder, batch_size: int = BATCH_SIZE, show_progress_bar: bool = False) -> np.ndarray:
    """One embedding per text, as a (number of texts, 384) float32 array.

    normalize_embeddings=True gives every embedding length 1 (as TF-IDF does with
    its vectors), so long and short posts are on the same scale.
    """
    embeddings = encoder.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    return np.asarray(embeddings, dtype=np.float32)


def embedding_paths(split: str, model_name: str = EMBEDDING_MODEL, cache_dir=PROCESSED_DIR):
    """data/processed/embeddings_all_minilm_l6_v2_<split>.npy and the matching .json."""
    stem = f"embeddings_{file_safe(model_name.split('/')[-1])}_{split}"
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}.json"


def _cache_matches(meta_path, model_name: str, post_ids: list) -> bool:
    """True if the saved embeddings are for this model and exactly these posts, in this order."""
    if not meta_path.exists():
        return False
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return meta.get("model_name") == model_name and meta.get("post_ids") == post_ids


def encode_splits(
    splits=None,
    model_name: str = EMBEDDING_MODEL,
    use_cache: bool = True,
    encoder=None,
    cache_dir=PROCESSED_DIR,
    show_progress_bar: bool = True,
) -> dict:
    """Embeddings for every part of the split, read from disk when possible.

    splits   the (train, val, test) tuple from load_splits(); loaded here if None
    encoder  an already loaded encoder; loaded only if some part must be encoded

    Returns {"train": {...}, "val": {...}, "test": {...}}, each with
        "X"                the embeddings, one row per post, in the order of the split
        "encode_time_sec"  seconds it took to encode this part (when it was encoded)
        "device"           where it was encoded, e.g. "cpu" or "cuda:0"
        "from_cache"       True if it was read from disk
    """
    if splits is None:
        splits = load_splits()
    cache_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    for name, part in zip(SPLIT_NAMES, splits):
        npy_path, meta_path = embedding_paths(name, model_name, cache_dir)
        post_ids = [int(i) for i in part[ID_COL]]

        if use_cache and npy_path.exists() and _cache_matches(meta_path, model_name, post_ids):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            out[name] = {"X": np.load(npy_path), "encode_time_sec": meta["encode_time_sec"],
                         "device": meta["device"], "from_cache": True}
            print(f"{name}: read {len(post_ids):,} embeddings from {npy_path.name}")
            continue

        if encoder is None:
            encoder = load_encoder(model_name)
        print(f"{name}: encoding {len(post_ids):,} posts with {model_name} ...")
        start = time.perf_counter()
        X = encode_texts(part[TEXT_COL], encoder, show_progress_bar=show_progress_bar)
        encode_time = time.perf_counter() - start
        device = str(getattr(encoder, "device", "unknown"))

        np.save(npy_path, X)
        meta = {
            "model_name": model_name,
            "split": name,
            "num_posts": len(post_ids),
            "dimensions": int(X.shape[1]),
            "max_seq_length": getattr(encoder, "max_seq_length", None),
            "encode_time_sec": round(encode_time, 2),
            "device": device,
            "created": datetime.now().isoformat(timespec="seconds"),
            "post_ids": post_ids,
        }
        with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f)
        out[name] = {"X": X, "encode_time_sec": round(encode_time, 2), "device": device, "from_cache": False}
        print(f"{name}: done in {encode_time:.1f} s on {device} -> {npy_path.name}")
    return out


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
def make_classifier(C: float = 1.0) -> LogisticRegression:
    """Logistic Regression on the embeddings (multinomial, lbfgs solver)."""
    return LogisticRegression(C=C, max_iter=3000, random_state=SEED)


def choose_C(X_train, y_train, X_val, y_val, grid=C_GRID) -> tuple[float, pd.DataFrame]:
    """Train one model per C on the training part and keep the C with the best validation macro-F1.

    The test part is not used here, so it stays untouched for the final evaluation.
    """
    rows = []
    for C in grid:
        clf = make_classifier(C).fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        rows.append({"C": C,
                     "val_accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
                     "val_macro_f1": round(float(f1_score(y_val, y_pred, average="macro")), 4)})
    table = pd.DataFrame(rows)
    best_C = float(table.loc[table["val_macro_f1"].idxmax(), "C"])
    return best_C, table


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """scikit-learn step that turns raw texts into sentence embeddings.

    It learns nothing (fit does nothing), so it can sit in front of a classifier that
    was trained on the saved embeddings. The encoder itself is not pickled: joblib
    saves only model_name, and the encoder is loaded again on the first transform().
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = BATCH_SIZE, device=None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if getattr(self, "_encoder", None) is None:
            self._encoder = load_encoder(self.model_name, self.device)
        if isinstance(X, str):  # a single post instead of a list of posts
            X = [X]
        return encode_texts(X, self._encoder, batch_size=self.batch_size)

    def __sklearn_is_fitted__(self):
        return True  # nothing to fit

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_encoder", None)  # keep the joblib file small (no 90 MB of weights)
        return state


def build_pipeline(classifier, model_name: str = EMBEDDING_MODEL) -> Pipeline:
    """Raw text in, prediction out: SentenceEmbedder -> trained classifier."""
    return Pipeline([("embed", SentenceEmbedder(model_name)), ("clf", classifier)])


# ---------------------------------------------------------------------------
# Training and evaluation for one task
# ---------------------------------------------------------------------------
def train_and_evaluate_embeddings(
    number_of_classes: int = 6,
    splits=None,
    embeddings=None,
    model_name: str = EMBEDDING_MODEL,
    save: bool = True,
):
    """Choose C on validation, train on train, evaluate on test. Returns (pipeline, results).

    Times in the results (seconds):
        encode_time_train_sec / _test_sec  encoding the training / test posts
        train_time_sec                     fitting the Logistic Regression only
        train_time_incl_encoding_sec       encoding the training posts + fitting
        pred_time_sec                      encoding the test posts + predicting: comparable
                                           to pred_time_sec of the TF-IDF pipelines, which
                                           also turn the raw text into features first
    """
    target = target_column(number_of_classes)
    if splits is None:
        splits = load_splits()
    if embeddings is None:
        embeddings = encode_splits(splits, model_name)
    train_data, val_data, test_data = splits
    X_train, X_val, X_test = (embeddings[name]["X"] for name in SPLIT_NAMES)

    start = time.perf_counter()
    best_C, c_table = choose_C(X_train, train_data[target], X_val, val_data[target])
    c_search_time = time.perf_counter() - start

    classifier = make_classifier(best_C)
    start = time.perf_counter()
    classifier.fit(X_train, train_data[target])
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = classifier.predict(X_test)
    classifier_pred_time = time.perf_counter() - start

    encode_train = embeddings["train"]["encode_time_sec"]
    encode_test = embeddings["test"]["encode_time_sec"]
    extra = {
        "embedding_model": model_name,
        "encoder_device": embeddings["test"]["device"],
        "embedding_dimensions": int(X_train.shape[1]),
        "best_C": best_C,
        "c_search": c_table.to_dict(orient="records"),
        "c_search_time_sec": round(c_search_time, 4),
        "encode_time_train_sec": encode_train,
        "encode_time_test_sec": encode_test,
        "encode_time_sec": round(encode_train + encode_test, 2),
        "train_time_incl_encoding_sec": round(encode_train + fit_time, 2),
        "classifier_pred_time_sec": round(classifier_pred_time, 4),
    }
    results = evaluate_model(
        test_data[target], y_pred,
        train_time=fit_time,
        pred_time=encode_test + classifier_pred_time,
        model_name=MODEL_NAME,
        target_name=target,
        labels=classifier.classes_,
        extra=extra,
    )
    if save:
        save_evaluation_report(results)
    return build_pipeline(classifier, model_name), results
