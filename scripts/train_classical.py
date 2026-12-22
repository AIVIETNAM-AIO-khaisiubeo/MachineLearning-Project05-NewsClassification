from newsclf.classical import train_and_eval_nb, train_and_eval_liSVM, train_and_eval_logReg
import joblib
import os
from newsclf.config import MODELS_DIR
from newsclf.model_io import save_model

if __name__ == "__main__":
    print("Naive Bayes running on 6 topic groups:")
    pl_nb_6 = train_and_eval_nb(number_of_classes = 6)
    save_model(pl_nb_6, 'Naive_Bayes', '6')

    print("Naive Bayes running on 20 topic groups:")
    pl_nb_20 = train_and_eval_nb(number_of_classes = 20)
    save_model(pl_nb_20, 'Naive_Bayes', '20')

    print('Linear SVM running on 6 topic groups:')
    pl_svm_6 = train_and_eval_liSVM(number_of_classes = 6)
    save_model(pl_svm_6, 'Linear_SVM', '6')

    print('Linear SVM running on 20 topic groups:')
    pl_svm_20 = train_and_eval_liSVM(number_of_classes = 20)
    save_model(pl_svm_20, 'Linear_SVM', '20')

    print('Logistic Regression running on 6 topic groups:')
    pl_logreg_6 = train_and_eval_logReg(number_of_classes = 6)
    save_model(pl_logreg_6, 'Logistic_Regression', '6')

    print('Logistic Regression running on 20 topic groups:')
    pl_logreg_20 = train_and_eval_logReg(number_of_classes = 20)
    save_model(pl_logreg_20, 'Logistic_Regression', '20')