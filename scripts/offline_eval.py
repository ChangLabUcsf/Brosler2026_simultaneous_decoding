import gc
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder
repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))
from multi_effector_decoding.preprocessing import (
    preprocess,
    perform_label_mapping,
    encode_labels,
    perform_jitter,
)
from multi_effector_decoding.training import k_fold_cross_val

def train_both_test_sg(X_isolated, y_isolated, X_simult, y_simult, config):
    
    n_test_folds = config["test_numfolds"]
    n_test_splits_to_run = config.get("test_splits", n_test_folds)
    n_targ = config["model_params"]["n_targ"]
    
    # Preprocess
    print('Preprocessing data...')
    X_isolated = preprocess(X_isolated, config)
    X_simult = preprocess(X_simult, config)
    print('Done.')
    
    # Set seeds
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    
    # Split into train_val and test
    rskf = RepeatedStratifiedKFold(n_splits = n_test_folds, n_repeats = 1, random_state = 42)
    ensemble_cm_all = np.zeros((n_targ, n_targ, n_test_splits_to_run)) 
    ensemble_test_acc_history = []
    
    for test_fold_idx, (train_val_index, test_index) in enumerate(rskf.split(X_simult, y_simult)):
        if test_fold_idx >= n_test_splits_to_run:  
            break
        config['cur_test_fold'] = test_fold_idx
        
        print(f"\n\n==========Test Fold {test_fold_idx + 1}/{n_test_splits_to_run}==========") 
        
         # Split simultaneous data into train/validation pool and held-out test set
        train_val_simult_data, test = X_simult[train_val_index], X_simult[test_index]
        train_val_simult_labels, test_y = y_simult[train_val_index], y_simult[test_index]
        print('Test dataset:', test.shape, test_y.shape)
        #print("Test label distribution before mapping:\n", pd.Series(test_y).value_counts())
        
        # Combine X isolated and X_simult
        train_val = np.concatenate((X_isolated, train_val_simult_data), axis=0)
        train_val_labels = np.concatenate((y_isolated, train_val_simult_labels), axis=0)
        print('Training dataset:', train_val.shape, train_val_labels.shape)
        #print("Training label distribution before mapping:\n", pd.Series(train_val_labels).value_counts())
        
        # Free memory by deleting variables no longer needed
        del train_val_simult_data, train_val_simult_labels
        gc.collect()  # Explicit garbage collection
        
        # Perform test label mapping / encoding
        test_y = perform_label_mapping(test_y, config)
        test_y, encoder = encode_labels(test_y)
        config['encoder'] = encoder
        #print("Test label distribution after mapping:\n", pd.Series(test_y).value_counts())
        
        # Perform time jitter (AKA return correct time window)
        test, test_y = perform_jitter(test, test_y, config, is_test = True)
        
        # Perform training and evaluating with k-fold cross val
        ensemble_test_acc, ensemble_cm, _ = k_fold_cross_val(train_val, train_val_labels, config, test=test, test_y=test_y)
        ensemble_cm_all[:, :, test_fold_idx] = ensemble_cm
        ensemble_test_acc_history.append(ensemble_test_acc)
        #print(f'ENSEMBLE TEST ACCURACY HISTORY', ensemble_test_acc_history)
        
        # Free more memory after each fold
        del train_val, train_val_labels, test, test_y
        gc.collect()
        
    return ensemble_test_acc_history, ensemble_cm_all

def train_and_eval_with_rest_fpr(X, y, config):
    """
    Train and evaluate a decoder with an added Rest class using nested cross-validation.

    Clean rest trials and opposite-modality trials are both mapped to the rest class label
    during training and accuracy evaluation. The original test labels are preserved so false positive rates can be computed separately
    for clean rest and opposite-modality trials.
    """

    n_test_folds = config["test_numfolds"]
    n_test_splits_to_run = config.get("test_splits", n_test_folds)
    n_targ = config["model_params"]["n_targ"]

    rest_label = 5855
    other_label = 58555
    rest_labels = config.get("rest_like_labels", [rest_label, other_label])

    # Preprocess
    print("Preprocessing data...")
    X = preprocess(X, config)
    print("Done.")

    # Set seeds
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Split into train_val and test
    rskf = RepeatedStratifiedKFold(
        n_splits=n_test_folds,
        n_repeats=1,
        random_state=42
    )

    ensemble_cm_all = np.zeros((n_targ, n_targ, n_test_splits_to_run))
    ensemble_test_acc_history = []
    ensemble_rest_fp_history = []
    ensemble_other_fp_history = []

    for test_fold_idx, (train_val_index, test_index) in enumerate(rskf.split(X, y)):
        if test_fold_idx >= n_test_splits_to_run:
            break

        config["cur_test_fold"] = test_fold_idx

        print(f"\n\n==========Test Fold {test_fold_idx + 1}/{n_test_splits_to_run}==========")

        # Split data into train/validation pool and held-out test set
        train_val, test = X[train_val_index], X[test_index]
        train_val_labels, test_y = y[train_val_index], y[test_index]

        print("Test dataset:", test.shape, test_y.shape)
        print("Training dataset:", train_val.shape, train_val_labels.shape)

        # ---------------------------------------------------------------------
        # TRAIN_VAL: keep raw labels, but map rest + opposite-modality to numerical rest label
        # ---------------------------------------------------------------------
        
        train_val_labels = np.array([
            rest_label if lab in rest_labels else lab
            for lab in train_val_labels
        ])

        # Fit encoder on training labels only
        encoder = LabelEncoder()
        encoder.fit(train_val_labels)
        config["encoder"] = encoder
        
        # ---------------------------------------------------------------------
        # TEST: preserve original labels for FPR, then map/encode for evaluation
        # ---------------------------------------------------------------------
        test_y_original = test_y.copy()
        config["test_y_original"] = test_y_original

        test_y_mapped = np.array([
            rest_label if lab in rest_labels else lab
            for lab in test_y
        ])

        test_y_encoded = encoder.transform(test_y_mapped)

        # Print encoding
        print("Ordered labels according to numerical mapping:")
        for index, label in enumerate(encoder.classes_):
            print(f"{index}: {label}")
            
        print(config['model_classes'])

        # Perform time jitter / return correct test-time window
        test, test_y_encoded = perform_jitter(
            test,
            test_y_encoded,
            config,
            is_test=True
        )

        # Perform training and evaluating with k-fold cross val
        ensemble_test_acc, ensemble_cm, ensemble_fp_results = k_fold_cross_val(
            train_val,
            train_val_labels,
            config,
            test=test,
            test_y=test_y_encoded
        )

        ensemble_cm_all[:, :, test_fold_idx] = ensemble_cm
        ensemble_test_acc_history.append(ensemble_test_acc)
        
        if ensemble_fp_results is not None:
            ensemble_rest_fp_history.append(
                ensemble_fp_results.get("ensemble_rest_fp_rate", np.nan)
            )
            ensemble_other_fp_history.append(
                ensemble_fp_results.get("ensemble_other_fp_rate", np.nan)
            )

        # Free memory after each fold
        del train_val, train_val_labels, test, test_y, test_y_mapped, test_y_encoded
        gc.collect()

    return ensemble_test_acc_history, ensemble_cm_all, ensemble_rest_fp_history, ensemble_other_fp_history
