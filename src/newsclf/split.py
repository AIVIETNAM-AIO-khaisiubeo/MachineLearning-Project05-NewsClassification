from sklearn.model_selection import train_test_split
import pandas as pd
from newsclf.config import SEED, TARGET_20

def make_stratified_split(clean_data, test_size = 0.15, val_size = 0.15, chosen_random_state = ):
    test_val_size = test_size + val_size

    # First, we split the original chunk into train, and whatsleft
    train_data, test_val_data = train_test_split(clean_data, test_size = test_val_size, stratify = clean_data[TARGET_20], 
                                                 random_state = chosen_random_state)
   
    # Then, we split the whatsleft into test and validate
    val_size = val_size / test_val_size
    test_data, val_data = train_test_split(test_val_data, test_size = val_size, stratify = test_val_data[TARGET_20], 
                                           random_state = chosen_random_state)

    return train_data, val_data, test_data
