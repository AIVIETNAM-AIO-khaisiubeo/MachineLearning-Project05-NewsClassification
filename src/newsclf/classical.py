from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from newsclf.config import TEXT_COL, TARGET_6, TARGET_20
import time
from newsclf.data import load_clean_split


#from newsclf.data import
from newsclf.evaluate import evaluate_model, save_evaluation_report

def train_and_eval_tfidf_nb(number_of_classes = 6):
    #load_clean_spit defined in data, which automatically take in the split ids and return corresponding data.
    train_data, test_data, val_data = load_clean_split()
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
        results = evaluate_model(y_test, y_pred, train_time, pred_time, 'TF-IDF, NAIVES BAYES', TARGET_6)
    elif (number_of_classes == 20):
        results = evaluate_model(y_test, y_pred, train_time, pred_time, "TF-IDF, NAIVES BAYES", TARGET_20)
    report_address = save_evaluation_report(results)

