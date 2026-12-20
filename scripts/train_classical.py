"""Train and evaluate the classical models for both tasks (T8, T9).

Run from the repository root:

    python scripts/train_classical.py

Trains TF-IDF + Naive Bayes, Logistic Regression and Linear SVM for the 6-class
(topic_group) and the 20-class (newsgroup) task on data/splits/train_ids.csv,
evaluates them on test_ids.csv and writes
    reports/results/<model>_<task>_test.json   scores and times (in git)
    models/tfidf_<model>_<6|20>.joblib (+ .json)  trained pipelines, saved with
                                               newsclf.model_io.save_model (T12, not in git)
"""

from newsclf.classical import MODEL_NAMES, train_and_evaluate
from newsclf.config import ROOT_DIR, set_seed
from newsclf.data import load_splits
from newsclf.evaluate import results_table
from newsclf.model_io import save_model


def main() -> None:
    set_seed()
    splits = load_splits()  # read once, used by all six runs
    train, val, test = splits
    print(f"Split: {len(train):,} train / {len(val):,} val / {len(test):,} test posts\n")

    for number_of_classes in [6, 20]:
        for model in MODEL_NAMES:
            print(f"{MODEL_NAMES[model]}, {number_of_classes} classes:")
            pipeline, results = train_and_evaluate(model, number_of_classes, splits=splits)
            path = save_model(pipeline, f"tfidf_{model}", number_of_classes, results)
            print(f"  accuracy {results['accuracy']:.4f}, macro-F1 {results['macro_f1']:.4f}, "
                  f"trained in {results['train_time_sec']:.1f} s -> {path.relative_to(ROOT_DIR)}\n")

    print(results_table().to_string(index=False))


if __name__ == "__main__":
    main()
