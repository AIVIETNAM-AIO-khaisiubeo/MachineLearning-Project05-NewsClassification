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

def load_splits():
    """Return (train, val, test) DataFrames with post_id, text, newsgroup, topic_group.
    Every model gets its data from here, so all models use the same split."""
    clean = pd.read_csv(CLEAN_DATA_PATH, keep_default_na = False).set_index(ID_COL)
    parts = []
    for name in ['train', 'val', 'test']:
        ids = pd.read_csv(SPLITS_DIR / f'{name}_ids.csv')[ID_COL]
        parts.append(clean.loc[ids].reset_index())
    return tuple(parts)
