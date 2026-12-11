import pandas as pd
from newsclf.config import CLEAN_DATA_PATH, ID_COL, SPLITS_DIR
    
def save_split_ids(train_data, test_data, val_data):
    # take the split IDs and using them to create train_ids, test_ids, val_ids.csv
    train_ids = train_data[['post_id']]
    test_ids = test_data[['post_id']]
    val_ids = val_data[['post_id']]

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_ids.to_csv(SPLITS_DIR / 'train_ids.csv', index = False, lineterminator = '\n')
    test_ids.to_csv(SPLITS_DIR / 'test_ids.csv', index = False, lineterminator = '\n')
    val_ids.to_csv(SPLITS_DIR / 'val_ids.csv', index = False, lineterminator = '\n')
