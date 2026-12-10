from sklearn.model_selection import train_test_split
import pandas as pd


def make_stratified_split(clean_data, test_size = 0.15, val_size = 0.15, chosen_random_state = 42):
    test_val_size = test_size + val_size

    # First, we split the original chunk into train, and whatsleft
    train_data, test_val_data = train_test_split(clean_data, test_size = test_val_size, stratify = clean_data['topic_group'], 
                                                 random_state = chosen_random_state)
   
    # Then, we split the whatsleft into test and validate
    val_size = val_size / test_val_size
    test_data, val_data = train_test_split(test_val_data, test_size = val_size, stratify = test_val_data['topic_group'], 
                                           random_state = chosen_random_state)

    return train_data, test_data, val_data