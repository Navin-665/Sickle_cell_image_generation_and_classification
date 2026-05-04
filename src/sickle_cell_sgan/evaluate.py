"""
Evaluation Module
==================
- SyntheticDataset:          Load saved synthetic images for classifier training
- generate_synthetic_images: Create synthetic training images (augmentation or GAN)
- plot_comparison:           Side-by-side accuracy/F1 curves + bar chart
- plot_confusion_matrices:   Before/After confusion matrix heatmaps
"""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.amp import autocast
from sklearn.metrics import confusion_matrix
from torchvision.utils import save_image, make_grid
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from . import config
from .models import Generator
from .data_utils import get_transforms
from .realistic_synthesis import generate_augmented_samples


class SyntheticDataset(Dataset):
    def __init__(self, root, transform):
        self.root = root
        self.transform = transform
        self.samples = []
        if os.path.exists(root):
            for fname in sorted(os.listdir(root)):
                if fname.endswith('.png'):
                    parts = fname.replace('.png', '').split('_')
                    for part in parts:
                        if part.startswith('class'):
                            label = int(part.replace('class', ''))
                            self.samples.append((os.path.join(root, fname), label))
                            break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def generate_synthetic_images(G, num_images, target_class, output_dir):
    """Generate realistic class-specific training images.

    The reliable path uses morphology-preserving augmentation from the real
    low-data class folder. If those source images are unavailable, it falls
    back to the GAN checkpoint for compatibility.
    """
    os.makedirs(output_dir, exist_ok=True)
    try:
        images = generate_augmented_samples(
            num_images,
            target_class,
            output_size=getattr(config, 'SYNTHETIC_IMAGE_SIZE', 256),
            seed=42 + target_class,
            output_dir=output_dir,
            save=True,
        )
        print(
            f"[*] Generated {len(images)} realistic augmented images for "
            f"class {config.CLASS_NAMES[target_class]}"
        )
        return
    except FileNotFoundError as exc:
        print(f"[!] Realistic augmentation unavailable: {exc}")
        if G is None:
            raise
        print("[!] Falling back to GAN generation.")

    # Unwrap compiled model
    G_raw = G._orig_mod if hasattr(G, '_orig_mod') else G
    G_raw.eval()

    # Large batch for maximum GPU saturation during inference
    batch_size = 64 if torch.cuda.is_available() else 16
    num_batches = (num_images + batch_size - 1) // batch_size
    count = 0

    with torch.no_grad(), autocast('cuda', enabled=config.USE_AMP):
        for b in range(num_batches):
            current_batch = min(batch_size, num_images - count)
            z      = torch.randn(current_batch, config.Z_DIM, config.Z_SPATIAL,
                                 config.Z_SPATIAL, device=config.DEVICE)
            labels = torch.full((current_batch,), target_class,
                                dtype=torch.long, device=config.DEVICE)
            fake   = G_raw(z, labels).float()   # cast back to FP32 for saving

            for i in range(current_batch):
                img = fake[i].cpu()
                img = (img * 0.5) + 0.5
                save_image(img, os.path.join(
                    output_dir, f'synthetic_class{target_class}_idx{count}.png'))
                count += 1

    print(f"[*] Generated {count} synthetic images for class {config.CLASS_NAMES[target_class]}")


def plot_comparison(hist_imbalanced, hist_balanced, final_metrics):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(hist_imbalanced['test_acc'], label='Real Only', color='#e74c3c', linewidth=2)
    axes[0].plot(hist_balanced['test_acc'], label='Balanced', color='#2ecc71', linewidth=2)
    axes[0].set_title('Test Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_imbalanced['test_f1'], label='Real Only', color='#e74c3c', linewidth=2)
    axes[1].plot(hist_balanced['test_f1'], label='Balanced', color='#2ecc71', linewidth=2)
    axes[1].set_title('Test F1-Score (Sickle Cell)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
    real_vals = [final_metrics['real'][k] for k in ['accuracy', 'f1', 'precision', 'recall']]
    syn_vals = [final_metrics['balanced'][k] for k in ['accuracy', 'f1', 'precision', 'recall']]

    x = np.arange(len(metrics))
    width = 0.35
    bars1 = axes[2].bar(x - width/2, real_vals, width, label='Real Only', color='#e74c3c', alpha=0.8)
    bars2 = axes[2].bar(x + width/2, syn_vals, width, label='Balanced', color='#2ecc71', alpha=0.8)
    axes[2].set_ylabel('Score')
    axes[2].set_title('Final Metrics', fontsize=12, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics)
    axes[2].legend()
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, alpha=0.3, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[2].annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'evaluation_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Saved: evaluation_comparison.png")


def plot_confusion_matrices(y_true_real, y_pred_real, y_true_bal, y_pred_bal):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cm_real = confusion_matrix(y_true_real, y_pred_real)
    cm_bal = confusion_matrix(y_true_bal, y_pred_bal)

    sns.heatmap(cm_real, annot=True, fmt='d', cmap='Reds', ax=axes[0],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    axes[0].set_title('Before GAN\n(Real Only)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')

    sns.heatmap(cm_bal, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                cbar=False, annot_kws={"size": 14, "weight": "bold"})
    axes[1].set_title('After GAN\n(Real + Synthetic)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')

    plt.suptitle('Confusion Matrix Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[*] Saved: confusion_matrices.png")
