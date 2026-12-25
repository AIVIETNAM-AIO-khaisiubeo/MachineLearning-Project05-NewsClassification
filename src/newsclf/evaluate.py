"""Evaluation helper used by every model (task T7).

    from newsclf.evaluate import evaluate_model, save_evaluation_report, results_table

    results = evaluate_model(y_test, y_pred, train_time, pred_time, "TF-IDF + Logistic Regression")
    save_evaluation_report(results)        # -> reports/results/tf_idf_logistic_regression_newsgroup_test.json
    results_table()                        # one row per saved result, for the comparison table

The results file name has no time stamp, so running a model again replaces its
old file instead of adding a new one: reports/results/ always holds exactly one
file per model, task and split.
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from newsclf.config import RESULTS_DIR, ROOT_DIR

def most_confused_pairs(cm, labels, top_n=10, normalize=True):
    """
    Extracts the top_n most confused (True Class -&gt; Predicted Class) pairs from a confusion matrix.
    
    Parameters:
        cm (list or np.ndarray): 2D confusion matrix (counts or normalized ratios).
        labels (list): List of string class names corresponding to rows/columns.
        top_n (int): Number of top confused pairs to return.
        normalize (bool): If True, computes relative percentage of true class samples.
        
    Returns:
        pd.DataFrame: Table with columns ['true_class', 'pred_class', 'value']
    """
    import numpy as np
    import pandas as pd

    cm_arr = np.array(cm)
    n_classes = len(labels)
    pairs = []

    for i in range(n_classes):
        for j in range(n_classes):
            if i == j:
                continue  # Ignore correct diagonal predictions
            pairs.append({
                "true_class": labels[i],
                "pred_class": labels[j],
                "count_or_rate": cm_arr[i, j]
            })

    df_pairs = pd.DataFrame(pairs)
    return df_pairs.sort_values(by="count_or_rate", ascending=False).head(top_n).reset_index(drop=True)

def evaluate_model(
    target_true,
    target_pred,
    train_time,
    pred_time,
    model_name,
    target_name=None,
    labels=None,
    split="test",
    extra=None,
) -> dict:
    """All required metrics for one model on one task.

    target_true, target_pred  true and predicted labels
    train_time, pred_time     seconds; train_time may be None for a model that is not trained
    model_name                name shown in tables, e.g. "TF-IDF + Linear SVM"
    target_name               "newsgroup" or "topic_group"; if None, the name of the
                              target_true Series is used (y_test = test[TARGET_20] has the name "newsgroup")
    labels                    label order for the confusion matrix; default: sorted labels.
                              Pass model.classes_ to give every model the same rows and columns.
    split                     the part the scores come from ("test" or "val")
    extra                     optional dict saved with the results, e.g. {"encode_time_sec": 12.3}
    """
    if target_name is None:
        target_name = getattr(target_true, "name", None)
    if target_name is None:
        raise ValueError("pass target_name='newsgroup' or target_name='topic_group'")

    # precision, recall, F1 and support of every class (zero_division=0: no warning
    # if a class is never predicted, its precision is reported as 0)
    class_report = classification_report(target_true, target_pred, output_dict=True, zero_division=0)

    accuracy = accuracy_score(target_true, target_pred)
    macro_f1 = f1_score(target_true, target_pred, average="macro", zero_division=0)

    # Labels from the true AND the predicted values, so no post falls out of the matrix
    seen = sorted(set(target_true) | set(target_pred))
    labels = seen if labels is None else list(labels) + [label for label in seen if label not in list(labels)]
    cm_normalized = confusion_matrix(target_true, target_pred, labels=labels, normalize="true")
    cm_counts = confusion_matrix(target_true, target_pred, labels=labels)

    results = {
        "model_name": model_name,
        "target_name": target_name,
        "split": split,
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "train_time_sec": None if train_time is None else round(float(train_time), 4),
        "pred_time_sec": round(float(pred_time), 4),
        "num_samples": len(target_true),
        "class_report": class_report,
        "confusion_matrix": cm_normalized.tolist(),  # rows = true class, each row sums to 1
        "confusion_matrix_counts": cm_counts.tolist(),
        "labels": [str(label) for label in labels],
    }
    if extra:
        results.update(extra)
    return results


def file_safe(name: str) -> str:
    """'TF-IDF + Naive Bayes' -> 'tf_idf_naive_bayes' (no spaces or commas in file names)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _to_json(value):
    """json.dump cannot write NumPy numbers and arrays by itself."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot save {type(value).__name__} as JSON")


def save_evaluation_report(results: dict, save_dir=RESULTS_DIR):
    """Save the results to <save_dir>/<model>_<target>_<split>.json and return the path."""
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{file_safe(results['model_name'])}_{results['target_name']}_{results['split']}.json"
    filepath = save_dir / filename

    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=4, default=_to_json)

    try:
        shown = filepath.relative_to(ROOT_DIR)
    except ValueError:  # a folder outside the repository
        shown = filepath
    print(f"Evaluation report saved to: {shown}")
    return filepath


def results_table(results_dir=RESULTS_DIR, split="test") -> pd.DataFrame:
    """One row per saved results file: model, task, accuracy, macro-F1 and times."""
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        if "accuracy" not in results or results.get("split", "test") != split:
            continue  # other JSON files, or another split
        rows.append(
            {
                "model": results["model_name"],
                "task": results["target_name"],
                "accuracy": results["accuracy"],
                "macro_f1": results["macro_f1"],
                "train_time_sec": results.get("train_time_sec"),
                "pred_time_sec": results.get("pred_time_sec"),
                "encode_time_sec": results.get("encode_time_sec"),
                "num_samples": results["num_samples"],
            }
        )
    columns = ["model", "task", "accuracy", "macro_f1", "train_time_sec", "pred_time_sec",
               "encode_time_sec", "num_samples"]
    table = pd.DataFrame(rows, columns=columns)
    table = table.dropna(axis=1, how="all")  # e.g. no encode_time_sec column while no model has one
    return table.sort_values(["task", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
