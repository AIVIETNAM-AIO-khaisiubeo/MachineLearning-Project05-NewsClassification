from newsclf.classical import train_and_eval_nb, train_and_eval_liSVM, train_and_eval_logReg
import joblib
import os
from newsclf.config import MODELS_DIR


if __name__ == "__main__":
    print("Naive Bayes running on 6 topic groups:")
    pl_nb_6 = train_and_eval_nb(number_of_classes = 6)
    joblib.dump(pl_nb_6, os.path.join(MODELS_DIR, 'Naive_Bayes_6'))

    print("Naive Bayes running on 20 topic groups:")
    pl_nb_20 = train_and_eval_nb(number_of_classes = 20)
    joblib.dump(pl_nb_20, os.path.join(MODELS_DIR, 'Naive_Bayes_20'))

    print('Linear SVM running on 6 topic groups:')
    pl_svm_6 = train_and_eval_liSVM(number_of_classes = 6)
    joblib.dump(pl_svm_6, os.path.join(MODELS_DIR, 'Linear_SVM_6'))

    print('Linear SVM running on 20 topic groups:')
    pl_svm_20 = train_and_eval_liSVM(number_of_classes = 20)
    joblib.dump(pl_svm_20, os.path.join(MODELS_DIR, 'Linear_SVM_20'))

    print('Logistic Regression running on 6 topic groups:')
    pl_logreg_6 = train_and_eval_logReg(number_of_classes = 6)
    joblib.dump(pl_logreg_6, os.path.join(MODELS_DIR, 'Logistic_Regression_6'))

    print('Logistic Regression running on 20 topic groups:')
    pl_logreg_20 = train_and_eval_logReg(number_of_classes = 20)
    joblib.dump(pl_logreg_20, os.path.join(MODELS_DIR, 'Logistic_Regression_20'))