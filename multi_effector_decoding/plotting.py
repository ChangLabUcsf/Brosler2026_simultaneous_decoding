import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

def plot_accuracy_boxplot(ensemble_test_accuracy_history, config):
    """
    Plot a boxplot of ensemble test accuracies.

    Saves the figure if config["model_save_path"] is not None.
    """

    tick_label = config["subject"]
    n_targ = config["model_params"]["n_targ"]

    # Get optional save path
    save_path = config.get("fig_save_path", None)

    # Create figure
    plt.figure(figsize=(2, 5))

    sns.boxplot(
        data=np.array(ensemble_test_accuracy_history) * 100,
        width=0.5,
        color="teal"
    )

    # Add chance line
    chance_accuracy = (1 / n_targ) * 100
    plt.axhline(
        y=chance_accuracy,
        color="k",
        linestyle="--",
        label="Chance"
    )

    # Format axes
    plt.xticks([0], [tick_label], fontsize=12)
    plt.yticks(fontsize=12)
    plt.ylabel("Ensemble Test Accuracy (%)", fontsize=12)

    plt.legend(
        fontsize=12,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1
    )

    # Remove borders
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Save only if path exists
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

        file_path = os.path.join(
            save_path,
            "ensemble_accuracy_boxplot.png"
        )

        plt.savefig(
            file_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.5
        )

        print(f"Saved accuracy boxplot to: {file_path}")

    # Show in notebook
    plt.show()

def sorted_conf_matrix(cm_mean, test_acc_mean, config, save_path=None, plot_type = None):
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    label_fontsize = 18
    tick_fontsize = 12 # changed from 18
    title_fontsize = 16
    
    model_classes = config["model_classes"]
    #print('Model classes, sorted conf:', model_classes)
    
    # Find the diagonal elements
    conf_matrix = cm_mean
    #print('conf_matrix.shape', conf_matrix.shape)
    diag = np.diag(conf_matrix)

    # Sort the diagonal elements in descending order
    sorted_indices = np.argsort(diag)[::-1]
    
    #print('sorted_indices', sorted_indices)

    # Rearrange the rows and columns of the confusion matrix
    conf_matrix = conf_matrix[sorted_indices][:, sorted_indices]

    # Calculate the sum of each row to get the total count per class
    row_sum = np.sum(conf_matrix, axis=1)

    # Calculate the percentage for each entry in the confusion matrix
    conf_matrix_percent = conf_matrix / row_sum[:, np.newaxis]

    conf_mat = sns.heatmap(conf_matrix_percent, cmap='binary', linewidth=0, annot=False, fmt=".1%", cbar=True, vmin = 0, vmax = 1)
    conf_mat.set_aspect('equal')
    model_classes = [model_classes[i] for i in sorted_indices]

       # Set axis labels
    ax.set_ylabel('Actual label', fontsize=label_fontsize+8)
    ax.set_xlabel('Predicted label', fontsize=label_fontsize+8)

    # Configure axis tick labels and positions
    ax.set_xticks(np.arange(len(model_classes)) + 0.5)
    ax.set_xticklabels(model_classes, rotation=90, fontsize=tick_fontsize)
    ax.set_yticks(np.arange(len(model_classes)) + 0.5)
    ax.set_yticklabels(model_classes, rotation=0, fontsize=tick_fontsize)
    ax.xaxis.set_tick_params(labeltop=False, top=False)
    ax.yaxis.set_tick_params(labelright=False, right=False)

    # Populate title text
    accuracy_text = (
        'Test Acc: {:.3f}%, Chance: {:.3f}%'
        .format(test_acc_mean * 100, (1 / len(model_classes)) * 100)
    )
    # Choose title based on plot type
    if plot_type == "ensemble":
        title_text = f'Ensemble Confusion Matrix\n{accuracy_text}'

    elif plot_type == "average_ensemble":
        title_text = f'Average Ensemble Confusion Matrix\n{accuracy_text}'

    else:
        title_text = (
            f'Confusion Matrix\n'
            f'Test Fold {config["cur_test_fold"]+1}, '
            f'Inner Fold {config["cur_train_fold"]+1}\n'
            f'{accuracy_text}'
        )
    
    ax.set_title(title_text, size=title_fontsize)

    # Set color bar label to show percentages
    cbar = conf_mat.collections[0].colorbar
    cbar.set_label('Accuracy', fontsize=label_fontsize)
    cbar.ax.tick_params(labelsize=tick_fontsize)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    
    # Save the plot to the figures folder
    try:
        # Save only if path provided
        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)

            if plot_type == "ensemble":
                file_path = os.path.join(
                    save_path,
                    f'ensemble_cm_test_fold_{config["cur_test_fold"]+1}.png'
                )

            elif plot_type == "average_ensemble":
                file_path = os.path.join(save_path, "average_ensemble_cm.png")

            else:
                file_path = os.path.join(
                    save_path,
                    f'cm_test_fold_{config["cur_test_fold"]+1}_train_fold_{config["cur_train_fold"]+1}.png'
                )

            plt.savefig(file_path, dpi=300, bbox_inches="tight", pad_inches=0.5)
            print(f"Saved confusion matrix to: {file_path}")

        # # Always display in notebook
        # plt.show()
        
        # Only display ensemble and average ensemble confusion matrices in notebook
        if plot_type in ["ensemble", "average_ensemble"]:
            plt.show()

        # Optional cleanup
        plt.close(fig)
    except Exception as e:
        print(f"Warning: unable to save confusion matrix. Error: {e}")
        
def plot_ensemble_fpr_boxplot(
    ensemble_rest_fp_history,
    ensemble_other_fp_history,
    config,
    title_suffix="Cross-trained",
    chance_fpr=10 / 11,
    figsize=(4, 5),
    fontsize=14,
):
    """
    Plot ensemble false positive rates for rest and other-modality trials.

    Args:
        ensemble_rest_fp_history: List/array of FPRs for rest trials across test folds.
        ensemble_other_fp_history: List/array of FPRs for other-modality trials across test folds.
        config: Config dictionary containing 'test_splits'.
        title_suffix: Text shown in parentheses in the plot title.
        chance_fpr: Chance-level FPR reference line. Default is 10/11.
        figsize: Figure size.
        fontsize: Font size for all plot text.
    """

    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fp_df = pd.DataFrame({
        "Rest": ensemble_rest_fp_history,
        "Other": ensemble_other_fp_history,
    })

    fp_df_long = fp_df.melt(
        var_name="Trial type",
        value_name="False positive rate"
    )

    fig, ax = plt.subplots(figsize=figsize)

    sns.boxplot(
        data=fp_df_long,
        x="Trial type",
        y="False positive rate",
        ax=ax
    )

    sns.stripplot(
        data=fp_df_long,
        x="Trial type",
        y="False positive rate",
        color="black",
        alpha=0.6,
        ax=ax
    )

    ax.set_ylabel("FPR (%)", fontsize=fontsize)
    ax.set_xlabel("Test trial type", fontsize=fontsize)
    ax.set_title(
        f"Ensemble FPR across {config['test_splits']} test folds\n({title_suffix})",
        fontsize=fontsize
    )

    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="both", labelsize=fontsize)

    # Remove border, keep only y-axis line
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)

    # Add chance line
    ax.axhline(
        y=chance_fpr,
        color="black",
        linestyle=":",
        linewidth=2,
    )

    ax.text(
        x=0.98,
        y=chance_fpr - 0.03,
        s="Chance",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=fontsize
    )

    plt.tight_layout()
    
    save_path = config.get("fig_save_path")

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, "ensemble_fpr_boxplot.png")
        fig.savefig(file_path, dpi=300, bbox_inches="tight")
        print(f"Saved FPR boxplot to: {file_path}")

    plt.show()
