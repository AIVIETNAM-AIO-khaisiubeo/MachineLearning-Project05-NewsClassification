"""Tests for saving, loading and predicting (task T12). Run with: pytest

Small models trained on a few made-up posts, saved to a temporary folder, so the
tests run in a second and need no trained models in models/.
"""

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from newsclf.model_io import list_models, load_model, model_paths, save_model
from newsclf.predict import class_probabilities, predict_post

TEXTS = ["the goalie saved the puck in overtime", "hockey game on ice tonight",
         "my graphics card renders polygons", "opengl shader for 3d graphics",
         "orbit of the space shuttle launch", "nasa rocket reached space"] * 3
LABELS = ["rec.sport.hockey", "rec.sport.hockey", "comp.graphics", "comp.graphics",
          "sci.space", "sci.space"] * 3


def trained(classifier):
    return Pipeline([("tfidf", TfidfVectorizer()), ("clf", classifier)]).fit(TEXTS, LABELS)


def test_save_and_load_give_the_same_predictions(tmp_path):
    model = trained(LogisticRegression())
    path = save_model(model, "tfidf_logreg", "20", {"accuracy": 0.7, "macro_f1": 0.69}, models_dir=tmp_path)
    assert path.name == "tfidf_logreg_20.joblib" and path.with_suffix(".json").exists()

    loaded = load_model("tfidf_logreg", 20, models_dir=tmp_path)
    assert list(loaded.predict(TEXTS)) == list(model.predict(TEXTS))
    assert load_model("tfidf_logreg", 20, models_dir=tmp_path) is loaded  # read from disk only once

    table = list_models(tmp_path)
    assert table.loc[0, "display_name"] == "TF-IDF + Logistic Regression"
    assert table.loc[0, "test_accuracy"] == 0.7


def test_missing_model_says_which_script_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_classical.py"):
        load_model("tfidf_linsvm", 6, models_dir=tmp_path)


def test_only_6_or_20_classes_and_safe_keys():
    with pytest.raises(ValueError):
        model_paths("tfidf_logreg", 7)
    with pytest.raises(ValueError):
        model_paths("Logistic Regression", 20)


def test_predict_post_returns_the_top_3_in_order():
    model = trained(LogisticRegression())
    result = predict_post("> quoted line\nthe goalie stopped the puck", model=model)
    assert result["label"] == model.predict([result["cleaned_text"]])[0] == "rec.sport.hockey"
    probabilities = [p for _, p in result["top"]]
    assert len(result["top"]) == 3 and probabilities == sorted(probabilities, reverse=True)
    assert result["confidence"] == probabilities[0]
    assert "quoted" not in result["cleaned_text"]  # cleaned like the training posts


def test_linear_svm_scores_become_probabilities_that_add_up_to_1():
    model = trained(LinearSVC())
    probabilities, source = class_probabilities(model, TEXTS[:4])
    assert "softmax" in source
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert list(model.classes_[probabilities.argmax(axis=1)]) == list(model.predict(TEXTS[:4]))


def test_empty_text_is_refused():
    with pytest.raises(ValueError):
        predict_post("   \n---------\n", model=trained(LogisticRegression()))
