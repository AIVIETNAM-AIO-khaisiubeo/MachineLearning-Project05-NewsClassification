"""Tests for the LIME explanations (task T18). Run with: pytest

Small models trained on a few made-up posts, so no trained models are needed.
"""

import re

import numpy as np
import pytest

pytest.importorskip("lime")  # LIME is in requirements-dl.txt, not in requirements.txt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from newsclf.embeddings import SentenceEmbedder
from newsclf.explain_lime import explain

TEXTS = ["the goalie saved the puck in overtime", "hockey game on ice tonight",
         "my graphics card renders polygons", "opengl shader for 3d graphics",
         "orbit of the space shuttle launch", "nasa rocket reached space"] * 3
LABELS = ["rec.sport.hockey", "rec.sport.hockey", "comp.graphics", "comp.graphics",
          "sci.space", "sci.space"] * 3
POST = "yesterday a goalie stopped a puck"


def trained(classifier):
    return Pipeline([("tfidf", TfidfVectorizer()), ("clf", classifier)]).fit(TEXTS, LABELS)


@pytest.mark.parametrize("classifier", [LogisticRegression(), LinearSVC()])
def test_the_words_that_decide_come_first(classifier):
    words = explain(POST, model=trained(classifier))
    assert {word for word, _ in words[:2]} == {"goalie", "puck"}
    assert words[0][1] > 0 and words[1][1] > 0
    sizes = [abs(weight) for _, weight in words]
    assert sizes == sorted(sizes, reverse=True)


def test_the_same_post_always_gets_the_same_weights():
    model = trained(LogisticRegression())
    assert explain(POST, model=model) == explain(POST, model=model)


def test_words_speak_against_another_class():
    words = dict(explain(POST, model=trained(LogisticRegression()), label="comp.graphics"))
    assert words["puck"] < 0


def test_fewer_words_are_the_start_of_the_longer_list():
    model = trained(LogisticRegression())
    text = "the goalie saved a puck and the rocket reached orbit with my 3d card tonight"
    assert explain(text, model=model, num_words=3) == explain(text, model=model, num_words=10)[:3]


def test_upper_and_lower_case_are_one_word():
    words = [word for word, _ in explain("Puck PUCK puck and a goalie", model=trained(LogisticRegression()))]
    assert words.count("puck") == 1
    assert all(word == word.lower() for word in words)


def test_the_post_is_cleaned_first():
    words = [word for word, _ in explain("> quoted line\nthe goalie stopped a puck",
                                         model=trained(LogisticRegression()))]
    assert "quoted" not in words


def test_a_text_without_words_is_refused():
    for text in ["", "?!"]:
        with pytest.raises(ValueError):
            explain(text, model=trained(LogisticRegression()))


def test_an_unknown_label_is_refused():
    with pytest.raises(ValueError, match="sci.med"):
        explain(POST, model=trained(LogisticRegression()), label="sci.med")


class ShortSightedEncoder:
    """Stands in for MiniLM: reads only the first 4 words and counts "puck" and "orbit" in them."""

    max_seq_length = 4

    def tokenizer(self, text, truncation, max_length, return_offsets_mapping):
        words = [match.span() for match in re.finditer(r"\S+", text)]
        return {"offset_mapping": words[:max_length]}

    def encode(self, texts, **kwargs):
        read = [text.split()[:self.max_seq_length] for text in texts]
        return np.array([[words.count("puck"), words.count("orbit")] for words in read], dtype=np.float32)


def test_words_after_the_limit_of_the_encoder_are_not_explained(monkeypatch):
    # as after load_model(): the encoder is not loaded before the first prediction
    monkeypatch.setattr("newsclf.embeddings.load_encoder", lambda *args: ShortSightedEncoder())
    classifier = LogisticRegression().fit([[1, 0], [0, 1]] * 5, ["rec.sport.hockey", "sci.space"] * 5)

    for label in [None, "rec.sport.hockey"]:
        model = Pipeline([("embed", SentenceEmbedder()), ("clf", classifier)])
        words = [word for word, _ in explain("the puck was fast orbit orbit orbit", model=model, label=label)]
        assert words[0] == "puck"
        assert "orbit" not in words
