from newsclf.classical import train_and_eval_tfidf_nb
if __name__ == "__main__":
    print("Now running on 6 topic groups:")
    train_and_eval_tfidf_nb(number_of_classes = 6)
    print("Now running on 20 topic groups:")
    train_and_eval_tfidf_nb(number_of_classes = 20)
