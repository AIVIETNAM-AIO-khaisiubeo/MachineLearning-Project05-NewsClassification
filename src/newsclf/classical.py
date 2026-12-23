from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from newsclf.config import TEXT_COL, TARGET_6, TARGET_20, SEED
import time
from newsclf.data import load_splits


#from newsclf.data import
from newsclf.evaluate import evaluate_model, save_evaluation_report

# model key -> name in the results table (model_io.py imports this)
MODEL_NAMES = {
    'nb': 'TF-IDF + Naive Bayes',
    'logreg': 'TF-IDF + Logistic Regression',
    'linsvm': 'TF-IDF + Linear SVM',
}

def target_column(number_of_classes):
    # 6 -> 'topic_group', 20 -> 'newsgroup' (model_io.py and embeddings.py import this)
    if (number_of_classes == 6):
        return TARGET_6
    elif (number_of_classes == 20):
        return TARGET_20
    raise ValueError(f"number_of_classes must be 6 or 20, not {number_of_classes!r}")


def train_and_eval_nb(number_of_classes = 6):
    #load_clean_spit defined in data, which automatically take in the split ids and return corresponding data.
    train_data, val_data, test_data = load_splits()
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
        ('clf', MultinomialNB(alpha=1.0))]) 

    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['nb'], TARGET_6)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['nb'], TARGET_20)
    save_evaluation_report(results)
    return pipeline

def train_and_eval_logReg(number_of_classes = 6):
    #load_clean_spit defined in data, which automatically take in the split ids and return corresponding data.
    train_data, val_data, test_data = load_splits()
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter = 1000, random_state = SEED))]) 

    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['logreg'], TARGET_6)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['logreg'], TARGET_20)
    save_evaluation_report(results)
    return pipeline

def train_and_eval_liSVM(number_of_classes = 6):
    #load_clean_spit defined in data, which automatically take in the split ids and return corresponding data.
    train_data, val_data, test_data = load_splits()
    x_train = train_data[TEXT_COL]
    x_test = test_data[TEXT_COL] 
    if (number_of_classes == 6):
        y_train = train_data[TARGET_6]
        y_test = test_data[TARGET_6]
    elif (number_of_classes == 20):
        y_train = train_data[TARGET_20]
        y_test = test_data[TARGET_20]
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LinearSVC(max_iter = 1000, random_state = SEED))]) 

    start_time = time.time()
    pipeline.fit(x_train, y_train)
    train_time = time.time() - start_time

    start_time = time.time()
    y_pred = pipeline.predict(x_test)
    pred_time = time.time() - start_time

    if (number_of_classes == 6):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['linsvm'], TARGET_6)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, MODEL_NAMES['linsvm'], TARGET_20)
    save_evaluation_report(results)
    return pipeline
