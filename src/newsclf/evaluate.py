import json
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import numpy as np
import pandas as pd
from newsclf.config import RESULTS_DIR
import re

def evaluate_model(target_true, target_pred, train_time, pred_time, model_name, target_name = None, labels = None, split = 'test', extra = None):

    if target_name is None:
        target_name = getattr(target_true, "name", None)
    if target_name is None:
        raise ValueError("pass target_name='newsgroup' or target_name='topic_group'")


    # calculate precision, recall and f1 of each class
    class_report = classification_report(target_true, target_pred, output_dict = True, zero_division = 0)

    accuracy = accuracy_score(target_true, target_pred)
    macro_f1 = f1_score(target_true, target_pred, average = 'macro')

    seen = sorted(set(target_true) | set(target_pred))
    labels = seen if labels is None else list(labels) + [l for l in seen if l not in list(labels)]
    cm_normalized = confusion_matrix(target_true, target_pred, labels=labels, normalize='true')
    cm_counts = confusion_matrix(target_true, target_pred, labels=labels)
    
    results = {
        "model_name": model_name,
        "target_name": target_name,
        "split": split,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "train_time_sec": None if train_time is None else round(train_time, 4),
        "pred_time_sec": round(pred_time, 4),
        "num_samples": len(target_true),
        "class_report": class_report,
        "confusion_matrix": cm_normalized.tolist(),
        "confusion_matrix_counts": cm_counts.tolist(),
        "labels": [l.item() if hasattr(l, "item") else l for l in labels]
    }
    if extra and isinstance(extra, dict): 
        results.update(extra)
    return results

def save_evaluation_report(results, save_path = RESULTS_DIR):
    os.makedirs(save_path, exist_ok = True)
    filename = f"{results['model_name']}_{results['target_name']}_{results['split']}.json"
    filepath = os.path.join(save_path, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, default=lambda x: x.tolist())
        
    print(f"Evaluation report saved to: {filepath}")
    return filepath

def most_confused_pairs(cm, labels, top_n=10, normalize=True):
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

def results_table(results_dir=RESULTS_DIR, split="test") -> pd.DataFrame:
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
    table = table.dropna(axis=1, how="all")  
    return table.sort_values(["task", "macro_f1"], ascending=[True, False]).reset_index(drop=True)


def file_safe(name: str) -> str:
    """'TF-IDF + Naive Bayes' -> 'tf_idf_naive_bayes' (no spaces or commas in file names)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")




