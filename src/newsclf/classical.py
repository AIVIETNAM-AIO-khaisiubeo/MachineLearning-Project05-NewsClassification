from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from newsclf.config import TEXT_COL, TARGET_6, TARGET_20, SEED
import time
from newsclf.evaluate import evaluate_model, save_evaluation_report

MODEL_NAMES = { "nb": "TF-IDF + Naive Bayes", 
               "logreg": "TF-IDF + Logistic Regression", 
               "linsvm": "TF-IDF + Linear SVM", }

def target_column(number_of_classes: int) -> str: 
    """6 -&gt; 'topic\_group', 20 -&gt; 'newsgroup'.""" 
    targets = {6: TARGET_6, 20: TARGET_20} 
    if number_of_classes not in targets: raise ValueError(f"number\_of\_classes must be 6 or 20, not {number_of_classes!r}") 
    return targets[number_of_classes]

def train_and_eval_nb(number_of_classes=6, splits=None):
    train_data, val_data, test_data = splits
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]
    pipeline = Pipeline([("tfidf", TfidfVectorizer(max_df=0.8, min_df=4, ngram_range=(1, 2))), 
                         ("clf", MultinomialNB(alpha=0.1))])
    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name='tfidf_nb', 
                                 target_name=TARGET_6, labels=pipeline.classes_)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name="tfidf_nb", 
                                 target_name=TARGET_20, labels=pipeline.classes_)
    save_evaluation_report(results)
    return pipeline, results

def train_and_eval_logReg(number_of_classes = 6, splits=None):
    train_data, val_data, test_data = splits
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]

    pipeline = Pipeline([("tfidf", TfidfVectorizer(max_df=0.8, min_df=4, ngram_range=(1, 1))), 
                         ("clf", LogisticRegression(max_iter=1000, random_state=SEED, C=1))])

    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name='tfidf_logreg', 
                                 target_name=TARGET_6, labels=pipeline.classes_)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name="tfidf_logreg", 
                                 target_name=TARGET_20, labels=pipeline.classes_)
    save_evaluation_report(results)
    return pipeline, results

def train_and_eval_liSVM(number_of_classes = 6, splits=None):
    train_data, val_data, test_data = splits
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]

    pipeline = Pipeline([("tfidf", TfidfVectorizer(max_df=0.8, min_df=1, ngram_range=(1, 1))), 
                         ("clf", LinearSVC(max_iter=1000, random_state=SEED, C=1))])


    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name='tfidf_linsvm', 
                                 target_name=TARGET_6, labels=pipeline.classes_)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, model_name="tfidf_linsvm", 
                                 target_name=TARGET_20, labels=pipeline.classes_)
    save_evaluation_report(results)
    return pipeline, results

#this is a unified, master function
def train_and_evaluate(model: str, number_of_classes: int = 6, splits=None):
    if model == "nb":
        return train_and_eval_nb(number_of_classes=number_of_classes, splits=splits)
    elif model == "logreg":
        return train_and_eval_logReg(number_of_classes=number_of_classes, splits=splits)
    elif model == "linsvm":
        return train_and_eval_liSVM(number_of_classes=number_of_classes, splits=splits)
