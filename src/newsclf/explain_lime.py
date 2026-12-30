"""Explain a single prediction with LIME (task T18).

    from newsclf.explain_lime import explain

    explain("My graphics card crashes in OpenGL")
    # [('graphics', 0.513), ('opengl', -0.122), ('crashes', -0.111), ...]  (rounded)

How LIME works
1. Make many copies of the post and delete random words from each copy.
2. Let the model predict every copy. If the probability of a class drops whenever
   a word is missing, that word was important for the class.
3. Fit a small linear model on these copies: which words are present -> probability.
   Copies that are closer to the original post count more. The coefficient of a word
   in this linear model is its weight.

LIME only needs the predicted probabilities, so it works for all our models. The
weights explain one prediction, not the whole model (for that, see newsclf.explain).
"""

import re

from lime.lime_text import LimeTextExplainer

from newsclf.clean import clean_text
from newsclf.config import SEED
from newsclf.model_io import load_model
from newsclf.predict import DEFAULT_MODEL, class_probabilities


def cut_to_encoder_limit(text: str, encoder) -> str:
    """The part of the text that the sentence encoder reads (256 word pieces for MiniLM).

    Without this, LIME would give weights to words the encoder never saw: when words
    at the start are deleted, words from behind the limit move forward and are read.
    """
    tokens = encoder.tokenizer(text, truncation=True, max_length=encoder.max_seq_length,
                               return_offsets_mapping=True)
    end = max(stop for _start, stop in tokens["offset_mapping"])
    return text[:end]


def explain(text: str, model_key: str = DEFAULT_MODEL, number_of_classes=20, label: str | None = None,
            num_words: int = 10, num_samples: int = 1000, model=None) -> list[tuple[str, float]]:
    """The words that influenced the prediction most, as (word, weight), strongest first.

    A positive weight speaks for the class, a negative weight against it. The words are
    in lower case, because none of our models distinguishes upper and lower case.

    label        the class to explain; if None, the predicted class
    num_words    how many words to return
    num_samples  how many copies of the post LIME makes; fewer is faster but less stable
    model        an already loaded model; if None, load_model(model_key, number_of_classes) is used
    """
    text = clean_text(text).lower()
    if not re.search(r"\w", text):
        raise ValueError("The text has no words after cleaning; paste a post with some words in it.")
    if model is None:
        model = load_model(model_key, number_of_classes)

    def predict(texts):
        return class_probabilities(model, texts)[0]

    classes = list(model.classes_)
    probabilities = predict([text])[0]
    if label is None:
        label = classes[probabilities.argmax()]
    if label not in classes:
        raise ValueError(f"the model has no class {label!r}; use one of {classes}")
    class_index = classes.index(label)

    if "embed" in model.named_steps:
        # the encoder is loaded now, because the model has already made a prediction
        text = cut_to_encoder_limit(text, model.named_steps["embed"]._encoder)

    # A new explainer with the same seed every time, so the same post always gets the same weights.
    # feature_selection="none": the linear model uses all words, and we keep the strongest ones
    explainer = LimeTextExplainer(random_state=SEED, feature_selection="none")
    explanation = explainer.explain_instance(text, predict, labels=[class_index], num_samples=num_samples)
    return [(str(word), float(weight)) for word, weight in explanation.as_list(label=class_index)[:num_words]]
