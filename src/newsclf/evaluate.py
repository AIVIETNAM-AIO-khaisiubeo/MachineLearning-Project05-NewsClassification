import json
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from newsclf.config import RESULTS_DIR


def evaluate_model(target_true, target_pred, train_time, pred_time, model_name, target_name, labels = None, split = 'test'):

    # calculate precision, recall and f1 of each class, save it as a library
    class_report = classification_report(target_true, target_pred, output_dict = True, zero_division = 0)

    accuracy = accuracy_score(target_true, target_pred)
    macro_f1 = f1_score(target_true, target_pred, average = 'macro')

    # labels from the true AND the predicted values, so no post is dropped from the matrix.
    # Pass labels=model.classes_ to give every model the same matrix rows and columns.
    seen = sorted(set(target_true) | set(target_pred))
    labels = seen if labels is None else list(labels) + [l for l in seen if l not in list(labels)]
    cm_normalized = confusion_matrix(target_true, target_pred, labels=labels, normalize='true')
    cm_counts = confusion_matrix(target_true, target_pred, labels=labels)
    
    # 4. Package metrics into a structured result dictionary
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
    
    return results

#we save the result into a json file, so that both 1D array(accuracy, macro f1) and 2D array(confusion matrix) are savable
def save_evaluation_report(results, save_path = RESULTS_DIR):
    os.makedirs(save_path, exist_ok = True)
    filename = f"{results['model_name']}_{results['target_name']}_{results['split']}.json"
    filepath = os.path.join(save_path, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, default=lambda x: x.tolist())
        
    print(f"Evaluation report saved to: {filepath}")
    return filepath
