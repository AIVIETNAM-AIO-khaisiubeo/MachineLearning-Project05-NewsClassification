import pandas as pd
    
def save_split_ids(train_data, test_data, val_data):
    # take the split IDs and using them to create train_ids, test_ids, val_ids.csv
    train_ids = train_data[['post_id']]
    test_ids = test_data[['post_id']]
    val_ids = val_data[['post_id']]

    train_ids.to_csv('D:\\HOC\\Sem5\\ML\\PROJECT\\MachineLearning-Project05-NewsClassification\\data\\splits\\train_ids.csv', index = False)
    test_ids.to_csv('D:\\HOC\\Sem5\\ML\\PROJECT\\MachineLearning-Project05-NewsClassification\\data\\splits\\test_ids.csv', index = False)
    val_ids.to_csv('D:\\HOC\\Sem5\\ML\\PROJECT\\MachineLearning-Project05-NewsClassification\\data\\splits\\val_ids.csv', index = False)
