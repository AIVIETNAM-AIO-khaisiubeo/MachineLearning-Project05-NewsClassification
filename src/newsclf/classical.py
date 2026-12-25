"""Classical models: TF-IDF features with Naive Bayes (T8), Logistic Regression and Linear SVM (T9).

    from newsclf.classical import train_and_evaluate

    pipeline, results = train_and_evaluate("logreg", number_of_classes=20)

The TF-IDF vectoriser and the classifier are one scikit-learn Pipeline, so the
vectoriser learns its vocabulary and IDF weights from the training posts only
(fit is called on the training part, the test part is only transformed).
"""

import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from newsclf.config import SEED, TARGET_6, TARGET_20, TEXT_COL
from newsclf.data import load_splits
from newsclf.evaluate import evaluate_model, save_evaluation_report

# TF-IDF settings shared by all three models. T13 tunes them with GridSearchCV
# and writes the best values here.
TFIDF_SETTINGS = {"max_features": 10000, "stop_words": "english", "ngram_range": (1, 2)}

# key -> name in the results table
MODEL_NAMES = {
    "nb": "TF-IDF + Naive Bayes",
    "logreg": "TF-IDF + Logistic Regression",
    "linsvm": "TF-IDF + Linear SVM",
}


def target_column(number_of_classes: int) -> str:
    """6 -> 'topic_group', 20 -> 'newsgroup'."""
    targets = {6: TARGET_6, 20: TARGET_20}
    if number_of_classes not in targets:
        raise ValueError(f"number_of_classes must be 6 or 20, not {number_of_classes!r}")
    return targets[number_of_classes]


def make_classifier(model: str):
    """A new, untrained classifier for the model key 'nb', 'logreg' or 'linsvm'."""
    if model == "nb":
        return MultinomialNB(alpha=0.1)
    if model == "logreg":
        return LogisticRegression(max_iter=1000, random_state=SEED, C = 1)
    if model == "linsvm":
        return LinearSVC(max_iter=1000, random_state=SEED, C = 1)
    raise ValueError(f"unknown model {model!r}; use one of {list(MODEL_NAMES)}")


def make_pipeline(model: str) -> Pipeline:
    """TF-IDF followed by the classifier, not yet trained."""
    if model == "nb":
        return Pipeline([("tfidf", 
                          TfidfVectorizer(max_df=0.8, min_df=4, ngram_range=(1, 2))), 
                         ("clf", make_classifier(model))])
    if model == "logreg":
        return Pipeline([("tfidf", 
                          TfidfVectorizer(max_df=0.8, min_df=4, ngram_range=(1, 1))), 
                         ("clf", make_classifier(model))])
    if model == "linsvm":
        return Pipeline([("tfidf", 
                          TfidfVectorizer(max_df=0.8, min_df=1, ngram_range=(1, 1))), 
                         ("clf", makef_classifier(model))])



def train_and_evaluate(model: str, number_of_classes: int = 6, splits=None, save: bool = True):
    """Train one model on the training part and evaluate it on the test part.

    splits  the (train, val, test) tuple from load_splits(); loaded hereß if None
            (pass it in when you train several models, so the CSV is read only once)
    save    write the results to reports/results/

    Returns (trained pipeline, results dict).
    """
    target = target_column(number_of_classes)
    train_data, _val_data, test_data = splits if splits is not None else load_splits()

    pipeline = make_pipeline(model)

    start_time = time.perf_counter()
    pipeline.fit(train_data[TEXT_COL], train_data[target])
    train_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    y_pred = pipeline.predict(test_data[TEXT_COL])
    pred_time = time.perf_counter() - start_time

    results = evaluate_model(
        test_data[target], y_pred, train_time, pred_time, MODEL_NAMES[model], target,
        labels=pipeline.classes_,
    )
    if save:
        save_evaluation_report(results)
    return pipeline, results


# The names used in T8 and T9, kept so older notebooks still work. They return the pipeline only.
def train_and_eval_nb(number_of_classes=6):
    return train_and_evaluate("nb", number_of_classes)[0]


def train_and_eval_logReg(number_of_classes=6):
    return train_and_evaluate("logreg", number_of_classes)[0]


def train_and_eval_liSVM(number_of_classes=6):
    return train_and_evaluate("linsvm", number_of_classes)[0]
