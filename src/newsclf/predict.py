"""From a pasted post to a prediction, for the UI (tasks T12, T19, T20).

    from newsclf.predict import predict_post

    result = predict_post("My graphics card crashes in OpenGL", "tfidf_logreg", number_of_classes=20)
    result["label"]        # 'comp.graphics'
    result["confidence"]   # 0.41, the probability of that label
    result["top"]          # [('comp.graphics', 0.41), ('comp.os.ms-windows.misc', 0.12), ...]

The text is cleaned with the same clean_text() as the training posts (T5), so the
models see the same kind of text in the UI as in training.
"""

import numpy as np

from newsclf.clean import clean_text, count_words
from newsclf.model_io import load_model

DEFAULT_MODEL = "tfidf_logreg"  # best TF-IDF model on the 20-class task, and it has probabilities


def class_probabilities(model, texts) -> tuple[np.ndarray, str]:
    """Probabilities of every class for every text, and where they come from.

    Logistic Regression and Naive Bayes give probabilities (predict_proba). Linear SVM
    gives only scores (decision_function); they are turned into numbers between 0 and 1
    that add up to 1 with the softmax function. These are NOT calibrated probabilities:
    bonus task B4 replaces them with calibrated ones (CalibratedClassifierCV).
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts)), "predict_proba"
    scores = np.asarray(model.decision_function(texts), dtype=float)
    if scores.ndim == 1:  # two classes: one score per text
        scores = np.column_stack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)  # avoids overflow in exp
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True), "softmax of SVM scores (not calibrated)"


def predict_post(text: str, model_key: str = DEFAULT_MODEL, number_of_classes=20, top_k: int = 3,
                 model=None) -> dict:
    """Predict the group of one post.

    model  an already loaded model; if None, load_model(model_key, number_of_classes) is used

    Returns a dict with
        label, confidence      the predicted group and its probability
        top                    the top_k groups with their probabilities, best first
        probability_source     "predict_proba" or "softmax of SVM scores (not calibrated)"
        cleaned_text, words    the text the model saw, and its number of words (the training
                               posts have at least 3 words, so the UI can warn below that)
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("The text is empty after cleaning; paste a post with some words in it.")
    if model is None:
        model = load_model(model_key, number_of_classes)

    probabilities, source = class_probabilities(model, [cleaned])
    probabilities = probabilities[0]
    best = np.argsort(probabilities)[::-1][:top_k]
    top = [(str(model.classes_[i]), float(probabilities[i])) for i in best]
    return {
        "model_key": model_key,
        "number_of_classes": len(model.classes_),
        "label": top[0][0],
        "confidence": top[0][1],
        "top": top,
        "probability_source": source,
        "cleaned_text": cleaned,
        "words": count_words(cleaned),
    }
