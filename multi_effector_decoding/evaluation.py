import torch
import numpy as np
from sklearn.metrics import confusion_matrix
import os
from .model import CnnRnn                
from .plotting import plot_accuracy_boxplot, sorted_conf_matrix  
from .utils import save_pickle, compute_false_positives, compute_rest_and_other_fpr       

def evaluate(X, y, best_model, config):
    """
    Evaluate a single trained model on test data.

    Args:
        X (numpy.ndarray or torch.Tensor): Test features of shape (n_samples, n_features, n_channels).
        y (numpy.ndarray or torch.Tensor): True labels for the test data, shape (n_samples,).
        best_model (dict): The state dictionary of the trained model (weights and parameters).
        config (dict): Configuration dictionary that includes:
            - 'device': 'cuda' or 'cpu' for model execution.
            - 'model_name': Name of the model to be used (e.g., 'CnnRnn').
            - 'model_params': Model-specific parameters (e.g., input/output dimensions).

    Returns:
        test_accuracy (float): Accuracy of the model on the test dataset.
        cm (numpy.ndarray): Confusion matrix comparing true labels with model predictions.
    """
        
    device = torch.device(config['device'])
    model_name = config['model_name']
    model_params = config['model_params']
    model_classes = {'CnnRnn': CnnRnn}
    n_targ = config['model_params']['n_targ']
    
    X_test = torch.tensor(X, dtype=torch.float32).to(device)
    y_test = torch.tensor(y, dtype=torch.int64).to(device)
    
    print(f"[Evaluate single model] X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    assert X_test.shape[0] == y_test.shape[0]
    
    with torch.no_grad():
        model = model_classes[model_name](**model_params).to(device)
        
        model.load_state_dict(best_model)
        model.eval()

        output = model(X_test)
        _, predicted = torch.max(output, 1)
        
        test_accuracy = (predicted == y_test).sum().item() / len(y_test)
        print(f"[Evaluate single model] Test accuracy: {test_accuracy * 100:.2f}%")
        print(f"[Evaluate single model] Chance accuracy: {(1 / n_targ) * 100:.2f}%")
    
    predicted_cm = predicted.cpu().numpy()
    actual_cm = y_test.cpu().numpy()
    assert predicted_cm.shape == actual_cm.shape, "Mismatch in shapes of predicted and actual labels arrays"
    
    cm = confusion_matrix(actual_cm, predicted_cm, labels = np.arange(n_targ))
    
    ############### FALSE POSITIVES
    if config.get('compute_fp', False) and 'test_y_original' in config:
        compute_rest_and_other_fpr(predicted, config, rest_label=5855, other_label=58555)

    elif config.get('compute_fp', False):
        compute_false_positives(predicted, y_test, config)
    ###############
    
    return test_accuracy, cm

def evaluate_ensemble_model(X, y, models_dict, config):
    """
    Evaluate an ensemble of models on test data.

    Args:
        X (numpy.ndarray or torch.Tensor): Test features of shape (n_samples, n_features, n_channels).
        y (numpy.ndarray or torch.Tensor): True labels for the test data, shape (n_samples,).
        models_dict (dict): Dictionary of model state dictionaries, where each key corresponds to a model
                            and the value is the model's weights.
        config (dict): Configuration dictionary that includes:
            - 'device': 'cuda' or 'cpu' for model execution.
            - 'model_name': Name of the model to be used (e.g., 'CnnRnn').
            - 'model_params': Model-specific parameters (e.g., input/output dimensions).

    Returns:
        reward (torch.Tensor): Tensor indicating whether each sample was correctly predicted using the averaged probabilities.
        test_acc (float): Accuracy of the ensemble (using averaged probabilities) on the test dataset.
        cm (numpy.ndarray): Confusion matrix comparing true labels with ensemble predictions (using averaged probabilities).
    """
        
    device = torch.device(config['device'])
    model_params = config['model_params']
    model_name = config['model_name']
    model_classes = {'CnnRnn': CnnRnn}
    n_targ = config['model_params']['n_targ']
    
    X_test = torch.tensor(X, dtype=torch.float32).to(device)
    y_test = torch.tensor(y, dtype=torch.int64).to(device)
    
    assert X_test.shape[0] == y_test.shape[0]
    
    #probabilities = np.zeros((len(models_dict), len(X_test), len(np.unique(y))))
    probabilities = np.zeros((len(models_dict), len(X_test), n_targ))
    predictions = np.zeros((len(models_dict), len(X_test)), dtype=int)
    
    for idx, (key, model_state_dict) in enumerate(models_dict.items()):
        model = model_classes[model_name](**model_params).to(device)    
        model.load_state_dict(model_state_dict)
        model.eval()

        with torch.no_grad():
            test_outputs = model(X_test)
            probabilities[idx] = torch.softmax(test_outputs, dim=1).cpu().numpy()
            predictions[idx] = torch.argmax(torch.softmax(test_outputs, dim=1), dim=1).cpu().numpy()

    average_probs = np.mean(probabilities, axis=0)
    predicted = torch.tensor(np.argmax(average_probs, axis=1), dtype=torch.long, device=device)
   
    reward = (predicted == y_test).float().to(device)
    test_acc = reward.sum().item() / y_test.size(0)

    print(
        f"\033[1m\nEvaluating {len(models_dict)}-model ensemble "
        f"on outer test fold {config['cur_test_fold'] + 1}\033[0m"
    )
    print(f"[Evaluate ensemble] Ensemble test accuracy: {test_acc * 100:.2f}%")
    print(f"[Evaluate ensemble] Chance accuracy: {(1 / n_targ) * 100:.2f}%")

    predicted_cm = predicted.cpu().numpy()
    actual_cm = y_test.cpu().numpy()
    assert predicted_cm.shape == actual_cm.shape
    cm = confusion_matrix(actual_cm, predicted_cm, labels = np.arange(n_targ))
    
    fp_results = None
    ############### FALSE POSITIVES
    if config.get('compute_fp', False) and 'test_y_original' in config:
        fp_results = compute_rest_and_other_fpr(predicted, config, rest_label=5855, other_label=58555, name = "ensemble")
        
    elif config.get('compute_fp', False):
        fp_rate = compute_false_positives(predicted, y_test, config)
        fp_results = {"ensemble_rest_fp_rate": fp_rate}
    ###############
    
    return test_acc, cm, fp_results

def average_ensemble_reporting(ensemble_test_acc_history, ensemble_cm_all, config):
    
    print("Reporting average ensemble results across test folds")

    # Compute average ensemble accuracy across test folds
    average_ensemble_test_acc = np.mean(ensemble_test_acc_history)
    
    # Plot average test accuracy boxplot
    plot_accuracy_boxplot(ensemble_test_acc_history, config)

    # Plot average ensemble confusion matrix
    sorted_conf_matrix(
        np.mean(ensemble_cm_all, axis=2),
        average_ensemble_test_acc,
        config,
        config["fig_save_path"],
        plot_type="average_ensemble"
    )

    print(f"Average ensemble test accuracy: {average_ensemble_test_acc * 100:.2f}%")