import numpy as np
from scipy import signal
from sklearn.preprocessing import LabelEncoder
import pandas as pd

def normalize(x, axis=-1, order=2):
    l2 = np.atleast_1d(np.linalg.norm(x, order, axis))
    l2[l2 == 0] = 1
    return x / np.expand_dims(l2, axis)

def preprocess(X, config):
    """
    Preprocess the data before splitting into train/test/val sets.
    
    This function extracts features (if specified), decimates, and normalizes feature streams.
    
    Args:
        X: Input data (numpy array).
        config: Configuration dictionary containing processing parameters.
        
    Returns:
        Preprocessed data (X)
    """
    
    downsampling_factor = config['downsampling_factor']
    feature_streams = config['feature_streams']
    chans = config['chans']
    in_channels = config['model_params']['in_channels']
    
    # Select only the channels/features used by the model
    if in_channels < X.shape[-1]:
        X = X[:, :, :in_channels]
    
    # Decimate the data
    #print('Decimating...')
    X = signal.decimate(X, downsampling_factor, axis=1, ftype='fir') 
    #print(f"Decimated data shape: {X.shape}")
    
    # Normalize feature streams separately
    #print('Normalizing feature streams...')
    for i in range(feature_streams):
        start = chans * i
        end = start + chans
        #print(f"Normalizing channels {start} to {end}")
        X[:, :, start:end] = normalize(X[:,:,start:end]) 
        
    return X

def perform_jitter(X, Y, config, is_test = False, fs = 200):
    """
    Perform data augmentation by jittering time windows of input data.
    
    Parameters:
    X (ndarray): Input data.
    Y (ndarray): Corresponding labels.
    config (dict): Configuration containing 'downsampling_factor', 'inds', and 'jits'.
    is_test (bool): Flag to indicate whether the function is augmenting test data (default is False).
    
    Returns:
    X_augmented (ndarray): Augmented or properly windowed input data.
    Y_augmented (ndarray): Corresponding labels for the augmented data.
    """
    
    #print('Augmenting testing (AKA returning proper time windows)' if is_test else 'Augmenting training')
    
    # Adjust jitters based on decimation factor
    decimate_factor = config['downsampling_factor']
    desired_indices = (np.array(config['inds'])/decimate_factor).astype(int)
    jitters = (np.array([] if is_test else config['jits']) * fs / decimate_factor).astype(int)
    #print('Applied jitters:', jitters)
    
    # Data augmentation logic
    all_data, all_labels = [], []
    if len(jitters) == 0:
        all_data.append(X[:, desired_indices[0]:desired_indices[1], :])
        all_labels.append(Y)
    else:
        for j in jitters:
            current_indices = desired_indices + j
            all_data.append(X[:, current_indices[0]:current_indices[1], :])
            all_labels.append(Y)
    
    if len(all_data) > 1:
        X_augmented = np.concatenate(all_data, axis=0)
        Y_augmented = np.concatenate(all_labels, axis=0)
    else:
        X_augmented, Y_augmented = all_data[0], all_labels[0]
     
    #print('Augmented data shape:', X_augmented.shape, 'Labels shape:', Y_augmented.shape)
    
    return X_augmented, Y_augmented

def perform_label_mapping(y, config):
    """
    Perform label mapping and encoding if label mapping is provided in the configuration.
 
    Parameters:
    y (ndarray): Labels array.
    config (dict): Configuration dictionary with optional 'label_mapping' key.

    Returns:
    y (ndarray): Mapped and encoded labels.
    """
    
    # Get label mapping from the config, if provided
    label_mapping = config.get('label_mapping', None)
    if label_mapping is not None:
        #print('Performing label mapping')
        label_mapping = {int(k): v for k, v in label_mapping.items()}
        #print('Label mapping:', label_mapping)
        #print("Label distribution before mapping:\n", pd.Series(y).value_counts())
        y = np.array([label_mapping.get(label, label) for label in y])
        #print("Label distribution after mapping:\n", pd.Series(y).value_counts())
        
    else:
        print('No label mapping performed')

    return y

def encode_labels(y):
    '''
    Encode labels
    '''
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    
    # Display ordered labels
    print("Ordered labels according to numerical mapping:")
    for index, label in enumerate(encoder.classes_):
        print(f"{index}: {label}")
        
    return y, encoder

def prepare_labels(y_train, y_val, config):
    encoder = config['encoder']
    y_train = perform_label_mapping(y_train, config)
    y_val = perform_label_mapping(y_val, config)
    y_train = encoder.transform(y_train)
    y_val = encoder.transform(y_val)
    
    # Print data distribution
    unique, counts = np.unique(y_train, return_counts=True)
    train_distribution = dict(zip(unique, counts))
    print("Training label distribution after mapping:", train_distribution)
    unique, counts = np.unique(y_val, return_counts=True)
    val_distribution = dict(zip(unique, counts))
    print("Validation label distribution after mapping", val_distribution)
    
    return y_train, y_val

def build_rest_class(X, y, X_rest, X_other, rest_lab = 5855, other_lab = 58555):
    
    rng = np.random.default_rng(42)
    
    # Calculate total trials to add to the rest class
    max_task_class_count = np.max(np.unique(y, return_counts=True)[1])
    
    # Balance number of true rest trials and opposite modality trials 
    n_rest_trials = max_task_class_count // 2
    n_other_trials = max_task_class_count // 2
    
    # Sample rest and opposite-modality trials
    rest_idx = rng.choice(X_rest.shape[0], size=n_rest_trials, replace=False)
    other_idx = rng.choice(X_other.shape[0], size=n_other_trials, replace=False)
    X_rest_sample = X_rest[rest_idx]
    y_rest_sample = np.full(n_rest_trials, rest_lab)
    X_other_sample = X_other[other_idx]
    y_other_sample = np.full(n_other_trials, other_lab)
    
    # Add to combined task dataset
    X_with_rest = np.concatenate([X, X_rest_sample, X_other_sample], axis=0)
    y_with_rest = np.concatenate([y, y_rest_sample, y_other_sample], axis=0)
    
    print("Added rest-class examples:")
    print(f"  True rest trials: {n_rest_trials}")
    print(f"  Opposite-modality trials: {n_other_trials}")
    print(f"  Final dataset shape: {X_with_rest.shape}")

    return X_with_rest, y_with_rest