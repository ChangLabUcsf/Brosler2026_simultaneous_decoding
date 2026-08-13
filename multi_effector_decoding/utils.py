import os
import pickle
import torch
import numpy as np
import json
from torch.utils.data import DataLoader, TensorDataset

# def load_data(path):
#     data = np.load(path, allow_pickle=True)
#     return data['X'], data['y']

def load_pickle_data(file_path):
    with open(file_path, "rb") as f:
        return pickle.load(f)

def load_json(filename):
    if not filename.endswith('.json'):
        filename += '.json'    
    with open(filename, 'r') as f:
        return json.load(f)

def create_dataloader(X, y, config, shuffle=True):
    """
    Converts data into PyTorch tensors and creates a DataLoader for training.

    Args:
        X (numpy array): data
        y (numpy array): labels
        batch_size (int): Batch size for DataLoader
        shuffle (bool): Whether to shuffle the data. Default is True.

    Returns:
        DataLoader: PyTorch DataLoader for the data.
    """
    batch_size = config['batch_size']
    
    # Convert data to PyTorch tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.int64)
    
    # Create TensorDataset
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # Create DataLoader
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return data_loader

def save_pickle(data, filename):
    if not filename.endswith('.pkl'):
        filename += '.pkl'
    with open(filename, 'wb') as f:
        pickle.dump(data, f)
        
def save_models(models_dict, config):
    
    """
    Save model state dictionaries and a copy of the config into a
    test-fold-specific folder.
    """
    
    # Create a folder for the current test fold
    cur_test_fold = config["cur_test_fold"]
    save_path = os.path.join(
        config["model_save_path"],
        f"test_fold_{cur_test_fold}"
    )

    # Create the directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)
    #print("Directory created or already exists:", save_path)
    
    print(f"[Save models] Saving models to: {save_path}")

    # Save a copy of the configuration file as .pkl in the models directory
    config_copy_path = os.path.join(save_path, "config.pkl")
    save_pickle(config, config_copy_path)

    # Save each model state dict as .pth
    for key, model_state_dict in models_dict.items():
        file_path = os.path.join(save_path, f"model_{key}.pth")
        torch.save(model_state_dict, file_path)

    print(f"[Save models] Saved {len(models_dict)} models and config.")
    
def compute_false_positives(predicted, y_test, config):
    
    print('Computing false positive rate for one rest class...')
    
    rest_lab = config["encoder"].transform([5855])[0]
    
    print(f'REST LAB IS {rest_lab}')
    fp_count = 0
    n_rest = 0
    for i in range(len(predicted)):
        pred_label = predicted[i].item()
        true_label = y_test[i].item()
        if true_label == rest_lab:
            n_rest += 1
            if pred_label != rest_lab:
                fp_count += 1
    fp_rate = fp_count / n_rest if n_rest > 0 else 0
    print('False positives (on rest trials):', fp_rate)
    print('Number of rest trials:', n_rest)
    return fp_rate

def compute_rest_and_other_fpr(predicted, config, rest_label=5855, other_label=58555, name = ""):
    
    print('Computing false positive rate for rest and "other" modality...')
    
    encoder = config['encoder']
    test_y_original = config['test_y_original']  # still contains 5855 vs 58555
    rest_idx = (test_y_original == rest_label)   # fix hardcoding
    other_idx = (test_y_original == other_label) # fix hardcoding
    # "Rest" index in encoder space
    rest_class_idx = encoder.transform([rest_label])[0]
    prefix = f"{name}_" if name else ""
    fp_results = {}
    # Rest FPR
    if rest_idx.sum() > 0:
        rest_fp_count = ((predicted.cpu().numpy()[rest_idx] != rest_class_idx)).sum()
        rest_fp_rate = rest_fp_count / rest_idx.sum()
        print("FPR on rest trials:", rest_fp_rate)
        fp_results.update({
            f"{prefix}rest_fp_rate": rest_fp_rate,
            f"{prefix}rest_fp_count": rest_fp_count,
            f"{prefix}n_rest_trials": rest_idx.sum()
        })
    # Other FPR
    if other_idx.sum() > 0:
        other_fp_count = ((predicted.cpu().numpy()[other_idx] != rest_class_idx)).sum()
        other_fp_rate = other_fp_count / other_idx.sum()
        print("FPR on other trials:", other_fp_rate)
        fp_results.update({
            f"{prefix}other_fp_rate": other_fp_rate,
            f"{prefix}other_fp_count": other_fp_count,
            f"{prefix}n_other_trials": other_idx.sum()
        })
    print('fp results:', fp_results)
    return fp_results