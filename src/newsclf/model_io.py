"""Saving and loading the trained models (task T12).

    from newsclf.model_io import save_model, load_model, list_models

    save_model(pipeline, "tfidf_logreg", 20, results)  # -> models/tfidf_logreg_20.joblib (+ .json)
    model = load_model("tfidf_logreg", 20)             # the one function the UI calls
    list_models()                                      # every saved model, for the UI's model selector

Every saved model is a scikit-learn Pipeline that takes raw text, so the UI uses
all of them the same way: model.predict([...]), and model.predict_proba([...]) where
the model has probabilities (see newsclf.predict for Linear SVM, which has none).

Model keys (the first part of the file name):
    tfidf_nb, tfidf_logreg, tfidf_linsvm   TF-IDF models, made by scripts/train_classical.py
    embed_minilm_logreg                    sentence embeddings + Logistic Regression,
                                           made by scripts/train_embeddings.py

The models are saved with joblib (not in git: run the two scripts to create them).
A joblib file only loads with the same scikit-learn version it was saved with, so
run the scripts again after upgrading scikit-learn. A fine-tuned Hugging Face model
would be saved with save_pretrained instead; the project uses T10, so none is needed.
"""

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from newsclf.classical import MODEL_NAMES, target_column
from newsclf.config import MODELS_DIR
from newsclf.embeddings import MODEL_KEY as EMBEDDING_MODEL_KEY
from newsclf.embeddings import MODEL_NAME as EMBEDDING_MODEL_NAME
from newsclf.evaluate import file_safe

# model key -> name shown in the UI and the results table
DISPLAY_NAMES = {f"tfidf_{key}": name for key, name in MODEL_NAMES.items()}
DISPLAY_NAMES[EMBEDDING_MODEL_KEY] = EMBEDDING_MODEL_NAME

# the script that creates each kind of model, for the error message of load_model()
TRAINING_SCRIPTS = {"tfidf": "scripts/train_classical.py", "embed": "scripts/train_embeddings.py"}


def _number_of_classes(number_of_classes) -> int:
    """Accept 6, 20, '6' or '20'."""
    number = int(number_of_classes)
    target_column(number)  # raises ValueError for anything but 6 or 20
    return number


def model_paths(model_key: str, number_of_classes, models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """models/<key>_<6|20>.joblib and the matching .json with information about the model."""
    if file_safe(model_key) != model_key:
        raise ValueError(f"use a model key with only lower-case letters, digits and '_', not {model_key!r}")
    stem = f"{model_key}_{_number_of_classes(number_of_classes)}"
    return models_dir / f"{stem}.joblib", models_dir / f"{stem}.json"


def save_model(model, model_key: str, number_of_classes, results: dict | None = None,
               models_dir: Path = MODELS_DIR) -> Path:
    """Save a trained pipeline and a small .json about it. Returns the path of the .joblib file.

    results  the dict from evaluate_model(); its test accuracy and macro-F1 are saved
             in the .json, so the UI can show them next to the model name
    """
    number = _number_of_classes(number_of_classes)
    model_path, info_path = model_paths(model_key, number, models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    info = {
        "model_key": model_key,
        "display_name": DISPLAY_NAMES.get(model_key, model_key),
        "number_of_classes": number,
        "target": target_column(number),
        "classes": [str(label) for label in getattr(model, "classes_", [])],
        "file": model_path.name,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    if results:
        info["test_accuracy"] = results.get("accuracy")
        info["test_macro_f1"] = results.get("macro_f1")
    with open(info_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)

    load_model.cache_clear()  # a model saved again must not be served from the old cache
    return model_path


@lru_cache(maxsize=None)
def load_model(model_key: str = "tfidf_logreg", number_of_classes=20, models_dir: Path = MODELS_DIR):
    """Load a saved model, e.g. load_model("tfidf_logreg", 20).

    Each model is read from disk only once; later calls return the same object, so
    the UI can call this on every click without waiting.
    """
    model_path, _ = model_paths(model_key, number_of_classes, models_dir)
    if not model_path.exists():
        script = TRAINING_SCRIPTS.get(model_key.split("_")[0], "the training script")
        raise FileNotFoundError(f"{model_path} does not exist yet. Run: python {script}")
    return joblib.load(model_path)


def list_models(models_dir: Path = MODELS_DIR) -> pd.DataFrame:
    """One row per saved model: key, name, number of classes, test scores and file name."""
    rows = []
    for model_path in sorted(models_dir.glob("*.joblib")):
        model_key, _, number = model_path.stem.rpartition("_")
        if number not in ("6", "20"):
            continue  # not saved by save_model()
        row = {"model_key": model_key, "display_name": DISPLAY_NAMES.get(model_key, model_key),
               "number_of_classes": int(number), "test_accuracy": None, "test_macro_f1": None}
        info_path = model_path.with_suffix(".json")
        if info_path.exists():
            with open(info_path, encoding="utf-8") as f:
                info = json.load(f)
            row.update({k: info.get(k) for k in ["display_name", "test_accuracy", "test_macro_f1"]})
        row["file"] = model_path.name
        rows.append(row)
    columns = ["model_key", "display_name", "number_of_classes", "test_accuracy", "test_macro_f1", "file"]
    return pd.DataFrame(rows, columns=columns)
