import torch
import torch.nn as nn
import torch.optim
import random
import numpy as np
import copy
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import sys
sys.path.append(str(Path.cwd().parent))
from .model import CnnRnn 
from .preprocessing import perform_jitter, prepare_labels
from .utils import save_models, create_dataloader  
from .evaluation import evaluate, sorted_conf_matrix, evaluate_ensemble_model  

def initialize_model(config):
    device = torch.device(config['device'])
    model_classes = {'CnnRnn': CnnRnn}
    model_name = config['model_name']
    model_params = config['model_params']

    model = model_classes[model_name](**model_params).to(device)
    
    config['optimizer'] = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    config['criterion'] = nn.CrossEntropyLoss()
        
    return model, config

def train(data_train, data_val, model, config):
    '''
    data_train: DataLoader containing X_train and y_train
    data_val: DataLoader containing X_val and y_val
    model: intialized model
    '''
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    
    device = torch.device(config['device'])
    optimizer = config['optimizer']
    criterion = config['criterion']
    max_epochs = config['max_epochs']
    patience = config['patience']
    min_epochs = config['min_epochs']
    
    model.to(device)
    
    patience_counter = 0
    best_val_accuracy = 0.0
    best_val_loss = float('inf')
    best_model = None
    
    for epoch in range(max_epochs):
        
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_samples = 0
        for X_batch, y_batch in data_train:
            X_batch = X_batch.float().to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()

            # Clip gradients here 
            nn.utils.clip_grad_norm_(model.parameters(), 1, 2)

            # Step with the optimizer
            optimizer.step()
            
            # Train loss and accuracy
            train_loss += loss.item() * len(y_batch) 
            
            predicted_labels = torch.argmax(output, dim=1, keepdim=False)
            correct_train += (predicted_labels == y_batch).sum().item()
            total_samples += len(y_batch)
        
        train_loss = train_loss/total_samples
        train_accuracy = correct_train/total_samples
            
        # Test on validation set
        val_loss, val_accuracy = validate(data_val, model, device, criterion)
        
        print(f'Epoch: {epoch} train loss: {train_loss:.5f} train acc: {train_accuracy:.5f} val loss: {val_loss:.5f} val acc: {val_accuracy}')
        
        # Early stopping check
        if val_accuracy > best_val_accuracy:
            patience_counter = 0
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
        elif val_accuracy == best_val_accuracy:
            patience_counter += 1
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = copy.deepcopy(model.state_dict())
        else:
            if epoch >= min_epochs:
                patience_counter += 1
        if patience_counter >= patience and epoch > min_epochs:
            print(f"Early stopping triggered at epoch {epoch}")
            break
            
    print(f"Best validation acc: {best_val_accuracy} Best validation loss: {best_val_loss}")
    
    return best_model

def validate(data_val, model, device, criterion):
    
    model.eval()
    model.to(device)
    val_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    
    with torch.no_grad():
        for X_val, y_val in data_val:
            # Get the inputs and labels from the DataLoader
            X_val = X_val.float().to(device)
            y_val = y_val.to(device)

            # Forward pass
            val_predictions = model(X_val)

            # Calculate batch loss
            loss = criterion(val_predictions, y_val)
            val_loss += loss.item() * len(y_val)  # Accumulate the weighted batch loss

            # Convert logits to class indices for accuracy calculation
            val_labels = torch.argmax(val_predictions, dim=1, keepdim=False)
            correct_predictions += (val_labels == y_val).sum().item()
            total_predictions += len(y_val)
    
    val_loss /= total_predictions
    val_accuracy = correct_predictions / total_predictions
    
    return val_loss, val_accuracy

def k_fold_cross_val(train_val, train_val_labels, config, test=None, test_y=None):
    
    '''
    train_val should already be balanced, decimated and normalized across feature streams
    test and test_y should already be fully processed (preprocess, jitter, map + encode labels)
    train_val_labels should NOT be label mapped yet
    '''
    print("-" * 80)
    print(f"Starting inner cross validation for outer test fold {config['cur_test_fold']}")
    print(f"Number of validation folds: {config['val_numfolds']}")
    print("-" * 80)

    skf = StratifiedKFold(n_splits = config['val_numfolds'], shuffle=True, random_state=42)
    models_dict = {} 
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_val, train_val_labels)): 
        print(f"\033[1m\nInner validation fold {fold + 1}/{config['val_numfolds']}\033[0m")
        config["cur_train_fold"] = fold

        ####(1)#### Split train/validation data for this fold
        X_train, X_val = train_val[train_idx], train_val[val_idx]
        y_train, y_val = train_val_labels[train_idx], train_val_labels[val_idx]
        
        #print(X_train.shape, y_train.shape, X_val.shape, y_val.shape)
        
        ####(2)#### Map and encode labels
        y_train, y_val = prepare_labels(y_train, y_val, config)
        #print('Train labels after mapping and encoding:', np.unique(y_train))

        ####(3)#### Time jitter data augmentation on training data
        if config['jits']:
            X_train, y_train = perform_jitter(X_train, y_train, config, is_test = False)
        else:
            X_train, y_train = perform_jitter(X_train, y_train, config, is_test = True) # if is_test = True, no augmentation is performed (just correct time window is returned)
        X_val, y_val = perform_jitter(X_val, y_val, config, is_test = True) # No augmentation on the validation data 

        ####(4)#### Create dataLoaders
        #print('Loading data into DataLoaders')
        data_train = create_dataloader(X_train, y_train, config, shuffle=True)
        data_val = create_dataloader(X_val, y_val, config, shuffle=True)

        ####(5)#### Initialize model
        #print('Initializing model')
        model, config = initialize_model(config)

        ####(6)#### Perform training
        print("Starting model training...")
        best_model = train(data_train, data_val, model, config)
        models_dict[fold] = best_model
        #print(f"Stored best model for inner fold {fold}.")
        
        ####(7)#### Evaluate on test
        if test is not None and len(test) > 0:
            test_acc, cm = evaluate(test, test_y, best_model, config)

            try:
                sorted_conf_matrix(cm, test_acc, config, config['fig_save_path'])
                
            except Exception as e:
                print(f"Error during confusion matrix plotting: {e}")
                print('Printing confusion matrix', cm)
                    
    ####(6)#### Save model 
    if config['model_save_path']:
        save_models(models_dict, config)
    
    ####(7)#### Evaluate ensemble
    if test is not None and len(test) > 0:
        
        ensemble_test_acc, ensemble_cm, ensemble_fp_results = evaluate_ensemble_model(test, test_y, models_dict, config)   
        
        try:
            sorted_conf_matrix(ensemble_cm, ensemble_test_acc, config, config['fig_save_path'], plot_type = "ensemble")
        except Exception as e:
            print(f"Error during confusion matrix plotting: {e}")
            print('Printing confusion matrix', ensemble_cm)
    
        return ensemble_test_acc, ensemble_cm, ensemble_fp_results

