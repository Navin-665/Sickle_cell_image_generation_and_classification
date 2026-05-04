"""Visual Sanity Check — Run this AFTER training to verify GAN output quality.

Changes from v1:
- Removed plt.show() to prevent blocking in background runs.
- Fixed imports for config_v2.
- Added explicit ASCII logging for Windows compatibility.
"""
import os
import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sickle_cell_sgan import config
from sickle_cell_sgan.models import Generator


def inspect_samples(sample_dir=config.SAMPLE_DIR, n_samples=16):
    """Load and display latest synthetic samples."""
    files = sorted([f for f in os.listdir(sample_dir) if f.startswith('sample_epoch')])
    if not files:
        print("[!] No samples found in " + sample_dir)
        return

    latest = files[-1]
    img_path = os.path.join(sample_dir, latest)
    img = Image.open(img_path)

    print("[*] Inspecting latest sample: " + latest)
    
    # Save the check plot
    plt.figure(figsize=(12, 6))
    plt.imshow(img)
    plt.axis('off')
    plt.title('Synthetic Samples - ' + latest)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'sanity_check_latest.png'), dpi=150)
    plt.close()

    # Check for noise: compute roughness metric
    img_np = np.array(img).astype(np.float32) / 255.0
    grad_x = np.abs(np.diff(img_np, axis=1)).mean()
    grad_y = np.abs(np.diff(img_np, axis=0)).mean()
    roughness = (grad_x + grad_y) / 2

    print("    Roughness score: " + f"{roughness:.4f}")
    if roughness > 0.15:
        print("    [!] WARNING: High roughness - likely noise.")
    else:
        print("    [OK] Roughness acceptable - structure detected.")


def generate_comparison_grid(G=None, real_loader=None, n=8):
    """Generate side-by-side real vs synthetic comparison."""
    if G is None:
        G = Generator(config.Z_DIM, config.NUM_CLASSES, config.CHANNELS, config.GEN_FEATURES).to(config.DEVICE)
        gen_path = os.path.join(config.OUTPUT_DIR, 'generator_v2.pth')
        if os.path.exists(gen_path):
            G.load_state_dict(torch.load(gen_path, map_location=config.DEVICE))
            print("[*] Loaded generator for comparison.")
        else:
            print("[!] No trained generator found.")
            return
    G.eval()

    fig, axes = plt.subplots(2, n, figsize=(n*2, 4))

    with torch.no_grad():
        # Synthetic
        z = torch.randn(n, config.Z_DIM, config.Z_SPATIAL, config.Z_SPATIAL, device=config.DEVICE)
        labels = torch.tensor([0]*(n//2) + [1]*(n//2), device=config.DEVICE)
        fake = G(z, labels)
        fake = (fake * 0.5 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()

        for i in range(n):
            axes[0, i].imshow(fake[i])
            axes[0, i].axis('off')
            cls = 'Normal' if i < n//2 else 'Sickle'
            axes[0, i].set_title('Synth ' + cls, fontsize=9)

    # Real images (placeholders if loader not provided)
    for i in range(n):
        axes[1, i].text(0.5, 0.5, 'Real\n(Check G:)', ha='center', va='center')
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel('Synthetic', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Real', fontsize=12, fontweight='bold')
    plt.suptitle('Real vs Synthetic Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'real_vs_synthetic.png'), dpi=150)
    plt.close()
    print("[*] Saved: real_vs_synthetic.png")


if __name__ == '__main__':
    print("="*60)
    print("DSGAN v2.0 - Visual Sanity Check")
    print("="*60)
    inspect_samples()
    generate_comparison_grid()
