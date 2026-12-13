import json
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from newsclf.config import TARGET_6, REPORTS_DIR
from datetime import datetime

def evaluate_model(target_true, target_pred, train_time, pred_time, model_name, target_name = TARGET_6):

    # calculate precision, recall and f1 of each class, save it as a library
    class_report = classification_report(target_true, target_pred, output_dict = True)

    # because class_report doesnt return accuracy and macro f1, we need to calculate them seperately   
    accuracy = accuracy_score(target_true, target_pred)
    macro_f1 = f1_score(target_true, target_pred, average = 'macro')

    labels = set(target_true) #first we remove duplicated labels
    labels = list(labels) #turn it into a list
    labels = sorted(labels) #we sort it, so that the order of the parameters is consistant across models => comparable
    cm_normalized = confusion_matrix(target_true, target_pred, labels=labels, normalize='true')
    
    # 4. Package metrics into a structured result dictionary
    results = {
        "model_name": model_name,
        "target_name": target_name,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "train_time_sec": round(train_time, 4),
        "pred_time_sec": round(pred_time, 4),
        "num_samples": len(target_true),
        "class_report": class_report,
        "confusion_matrix": cm_normalized.tolist(),
        "labels": labels,
    }
    
    return results

#we save the result into a json file, so that both 1D array(accuracy, macro f1) and 2D array(confusion matrix) are savable
def save_evaluation_report(results):
    timestamp = datetime.now().strftime("%y%m%d_%H%M")
    filename = f"{results['model_name']}_{results['target_name']}_{timestamp}.json"
    filepath = os.path.join(REPORTS_DIR, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"Evaluation report saved to: {filepath}")
