import pandas as pd
import os
from newsclf.config import SPLITS_DIR, CLEAN_DATA_PATH, ID_COL

SPLIT_NAMES = ["train", "val", "test"]
    
def save_split_ids(train_data, test_data, val_data):

    # take the split IDs and using them to create train_ids, test_ids, val_ids.csv
    train_ids = train_data[['post_id']]
    test_ids = test_data[['post_id']]
    val_ids = val_data[['post_id']]

    train_ids.to_csv(os.path.join(SPLITS_DIR, 'train_ids.csv' ), index = False)
    test_ids.to_csv(os.path.join(SPLITS_DIR, 'test_ids.csv'), index = False)
    val_ids.to_csv(os.path.join(SPLITS_DIR, 'val_ids.csv'), index = False)


def load_splits(): # we only save the csv file containing the post ids, so this function extract the contents
    train_ids = pd.read_csv(os.path.join(SPLITS_DIR, 'train_ids.csv'))
    test_ids = pd.read_csv(os.path.join(SPLITS_DIR, 'train_ids.csv'))
    val_ids = pd.read_csv(os.path.join(SPLITS_DIR, 'train_ids.csv'))

    clean_data = pd.read_csv(CLEAN_DATA_PATH)

    train_data = clean_data.merge(train_ids, on = ID_COL)
    test_data = clean_data.merge(test_ids, on = ID_COL)
    val_data = clean_data.merge(val_ids, on = ID_COL)

    return train_data, test_data, val_data