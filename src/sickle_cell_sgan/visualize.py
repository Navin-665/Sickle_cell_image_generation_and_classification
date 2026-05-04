"""Visualization utilities for class distribution, confusion matrices, and metrics."""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from . import config


def plot_class_distribution(before_counts, after_counts, save_path=None):
    """Bar chart showing class distribution before and after GAN augmentation.

    Args:
        before_counts: dict {'NORMAL': int, 'SICKLE_CELL': int}
        after_counts: dict {'NORMAL': int, 'SICKLE_CELL': int}
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    classes = list(before_counts.keys())
    x = np.arange(len(classes))
    width = 0.35

    before_vals = [before_counts[c] for c in classes]
    after_vals = [after_counts[c] for c in classes]

    bars1 = ax.bar(x - width/2, before_vals, width, label='Before GAN (Real Only)', color='#e74c3c', alpha=0.8)
    bars2 = ax.bar(x + width/2, after_vals, width, label='After GAN (Real + Synthetic)', color='#2ecc71', alpha=0.8)

    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_title('Class Distribution: Before vs After DSGAN Augmentation', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.savefig(os.path.join(config.OUTPUT_DIR, 'class_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Class distribution chart saved.")


def plot_confusion_matrices(y_true_real, y_pred_real, y_true_bal, y_pred_bal, save_path=None):
    """Side-by-side confusion matrices for imbalanced vs balanced models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cm_real = confusion_matrix(y_true_real, y_pred_real)
    cm_bal = confusion_matrix(y_true_bal, y_pred_bal)

    # Before GAN
    sns.heatmap(cm_real, annot=True, fmt='d', cmap='Reds', ax=axes[0],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    axes[0].set_title('Before GAN Augmentation\n(Real Only: 120 Normal / 40 Sickle)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=11)
    axes[0].set_xlabel('Predicted Label', fontsize=11)

    # After GAN
    sns.heatmap(cm_bal, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    axes[1].set_title('After GAN Augmentation\n(Real + Synthetic: 120 Normal / 120 Sickle)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=11)
    axes[1].set_xlabel('Predicted Label', fontsize=11)

    plt.suptitle('Confusion Matrix Comparison: Impact of DSGAN Synthetic Augmentation', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.savefig(os.path.join(config.OUTPUT_DIR, 'confusion_matrices_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Confusion matrices saved.")


def plot_metrics_comparison(metrics_dict, save_path=None):
    """Bar chart comparing metrics before and after augmentation.

    Args:
        metrics_dict: {'Before': {'accuracy':..., 'f1':...}, 'After': {...}}
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
    before_vals = [metrics_dict['Before'][k] for k in ['accuracy', 'f1', 'precision', 'recall']]
    after_vals = [metrics_dict['After'][k] for k in ['accuracy', 'f1', 'precision', 'recall']]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width/2, before_vals, width, label='Before GAN', color='#e74c3c', alpha=0.8)
    bars2 = ax.bar(x + width/2, after_vals, width, label='After GAN', color='#2ecc71', alpha=0.8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Diagnostic Performance: Impact of DSGAN Augmentation', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    # Highlight recall improvement
    recall_idx = 3
    ax.annotate('', xy=(recall_idx + width/2, after_vals[recall_idx]), 
                xytext=(recall_idx - width/2, before_vals[recall_idx]),
                arrowprops=dict(arrowstyle='->', color='blue', lw=2))
    ax.text(recall_idx + 0.3, (before_vals[recall_idx] + after_vals[recall_idx])/2, 
            f'+{after_vals[recall_idx]-before_vals[recall_idx]:.2f}',
            fontsize=11, color='blue', fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.savefig(os.path.join(config.OUTPUT_DIR, 'metrics_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Metrics comparison chart saved.")


def plot_classifier_history(history, metrics_path=None, loss_path=None):
    """Plot classifier metrics and training loss for the current model."""
    if not history or not history.get('test_acc'):
        print("[!] Classifier history unavailable; skipping plots.")
        return

    epochs = np.arange(1, len(history['test_acc']) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    metrics = [
        ("Accuracy", history.get('test_acc', []), '#00b894'),
        ("F1-Score", history.get('test_f1', []), '#d63031'),
        ("Precision", history.get('test_precision', []), '#0984e3'),
        ("Recall", history.get('test_recall', []), '#fdcb6e'),
    ]

    for ax, (title, values, color) in zip(axes.flatten(), metrics):
        ax.plot(epochs, values, color=color, linewidth=2)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if metrics_path:
        plt.savefig(metrics_path, dpi=150, bbox_inches='tight')
    else:
        plt.savefig(os.path.join(config.OUTPUT_DIR, 'classifier_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Classifier metrics plot saved.")

    loss_vals = history.get('train_loss', [])
    if loss_vals:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, loss_vals, color='#6c5ce7', linewidth=2)
        ax.set_title('Training Loss', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if loss_path:
            plt.savefig(loss_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(os.path.join(config.OUTPUT_DIR, 'classifier_loss.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("[*] Classifier loss plot saved.")
