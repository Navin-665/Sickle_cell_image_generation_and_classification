"""Edge Map Validator — Prove structure, not just smoothness.

Examiners will ask: "How do you know it's not just blurred circles?"
This script answers that with Canny edge comparison + shape descriptors.

Metrics:
- Edge density: synthetic should match real (not too sparse, not too dense)
- Hu moments: shape invariants (roundness vs. elongation)
- Eccentricity: crescent shapes have high eccentricity
"""
import os
import sys
from pathlib import Path
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import stats
from torchvision.utils import save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sickle_cell_sgan import config
from sickle_cell_sgan.models import Generator


def canny_edge_map(img_np, low=50, high=150):
    """img_np: (H, W, 3) in [0,1]"""
    gray = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return edges


def edge_density(edges):
    return np.sum(edges > 0) / edges.size


def shape_descriptors(img_np):
    """Compute Hu moments and eccentricity from binary mask."""
    gray = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {'hu': np.zeros(7), 'eccentricity': 0, 'area': 0}

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < 100:
        return {'hu': np.zeros(7), 'eccentricity': 0, 'area': area}

    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()

    # Eccentricity from second moments
    if moments['mu20'] + moments['mu02'] > 0:
        ecc = ((moments['mu20'] - moments['mu02'])**2 + 4*moments['mu11']**2) / (moments['mu20'] + moments['mu02'])**2
    else:
        ecc = 0

    return {'hu': hu, 'eccentricity': ecc, 'area': area}


def validate_structure(G=None, real_loader=None, n_samples=50):
    """Compare synthetic vs real on edge density and shape descriptors."""

    if G is None:
        G = Generator(config.Z_DIM, config.NUM_CLASSES, config.CHANNELS, config.GEN_FEATURES).to(config.DEVICE)
        gen_path = os.path.join(config.OUTPUT_DIR, 'generator_v2.pth')
        if os.path.exists(gen_path):
            G.load_state_dict(torch.load(gen_path, map_location=config.DEVICE))
        else:
            print("❌ No trained generator found.")
            return
    G.eval()

    print("="*60)
    print("EDGE & SHAPE VALIDATION — Real vs Synthetic")
    print("="*60)

    # Generate synthetic samples
    syn_edges, syn_hu, syn_ecc = [], [], []
    real_edges, real_hu, real_ecc = [], [], []

    with torch.no_grad():
        for _ in range(n_samples // config.BATCH_SIZE_GAN + 1):
            z = torch.randn(config.BATCH_SIZE_GAN, config.Z_DIM, config.Z_SPATIAL, config.Z_SPATIAL, device=config.DEVICE)
            labels = torch.randint(0, config.NUM_CLASSES, (config.BATCH_SIZE_GAN,), device=config.DEVICE)
            fake = G(z, labels)
            fake = (fake * 0.5 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()

            for i in range(fake.shape[0]):
                edges = canny_edge_map(fake[i])
                syn_edges.append(edge_density(edges))
                desc = shape_descriptors(fake[i])
                syn_hu.append(desc['hu'])
                syn_ecc.append(desc['eccentricity'])
                if len(syn_edges) >= n_samples:
                    break
            if len(syn_edges) >= n_samples:
                break

    syn_edges = np.array(syn_edges[:n_samples])
    syn_hu = np.array(syn_hu[:n_samples])
    syn_ecc = np.array(syn_ecc[:n_samples])

    # Get real samples
    if real_loader is not None:
        count = 0
        for imgs, _ in real_loader:
            imgs = (imgs * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).numpy()
            for i in range(imgs.shape[0]):
                edges = canny_edge_map(imgs[i])
                real_edges.append(edge_density(edges))
                desc = shape_descriptors(imgs[i])
                real_hu.append(desc['hu'])
                real_ecc.append(desc['eccentricity'])
                count += 1
                if count >= n_samples:
                    break
            if count >= n_samples:
                break

    real_edges = np.array(real_edges[:n_samples])
    real_hu = np.array(real_hu[:n_samples])
    real_ecc = np.array(real_ecc[:n_samples])

    # Statistical comparison
    print(f"\n{'Metric':<25} {'Real Mean':>12} {'Synth Mean':>12} {'p-value':>12} {'Verdict':>15}")
    print("-" * 80)

    # Edge density
    if len(real_edges) > 0:
        t_stat, p_val = stats.ttest_ind(real_edges, syn_edges)
        verdict = "✅ MATCH" if p_val > 0.05 else "❌ MISMATCH"
        print(f"{'Edge Density':<25} {real_edges.mean():>12.4f} {syn_edges.mean():>12.4f} {p_val:>12.4f} {verdict:>15}")

        # Eccentricity
        t_stat, p_val = stats.ttest_ind(real_ecc, syn_ecc)
        verdict = "✅ MATCH" if p_val > 0.05 else "❌ MISMATCH"
        print(f"{'Eccentricity':<25} {real_ecc.mean():>12.4f} {syn_ecc.mean():>12.4f} {p_val:>12.4f} {verdict:>15}")

        # Hu moment 1 (scale invariant, most stable)
        t_stat, p_val = stats.ttest_ind(real_hu[:, 0], syn_hu[:, 0])
        verdict = "✅ MATCH" if p_val > 0.05 else "❌ MISMATCH"
        print(f"{'Hu Moment 1':<25} {real_hu[:,0].mean():>12.4f} {syn_hu[:,0].mean():>12.4f} {p_val:>12.4f} {verdict:>15}")

    print("\n" + "="*60)
    print("INTERPRETATION:")
    print("="*60)
    print("""
Edge Density MATCH -> Synthetic images have similar edge complexity to real.
                     If synthetic is LOWER -> too smooth (blur, not structure)
                     If synthetic is HIGHER -> too noisy (texture artifacts)

Eccentricity MATCH -> Synthetic shapes have similar elongation to real.
                     Sickle cells should have HIGHER eccentricity than Normal.
                     If both classes have same eccentricity -> no morphology learning.

Hu Moment 1 MATCH  -> Synthetic shapes are statistically similar in roundness.
    """)

    # Visualization
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Sample images and edges
    with torch.no_grad():
        z = torch.randn(4, config.Z_DIM, config.Z_SPATIAL, config.Z_SPATIAL, device=config.DEVICE)
        labels = torch.tensor([0, 0, 1, 1], device=config.DEVICE)
        fake = G(z, labels)
        fake = (fake * 0.5 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()

    for i in range(4):
        axes[0, i].imshow(fake[i])
        axes[0, i].set_title(f'Synthetic {"Normal" if i < 2 else "Sickle"}')
        axes[0, i].axis('off')

        edges = canny_edge_map(fake[i])
        axes[1, i].imshow(edges, cmap='gray')
        axes[1, i].set_title(f'Edges (density={edge_density(edges):.3f})')
        axes[1, i].axis('off')

    plt.suptitle('Synthetic Samples + Canny Edge Maps — Structure Validation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'edge_validation.png'), dpi=150)
    plt.close()
    print(f"\n[*] Saved: {os.path.join(config.OUTPUT_DIR, 'edge_validation.png')}")


if __name__ == '__main__':
    from sickle_cell_sgan.data_utils import get_dataloaders
    _, _, test_loader, _, _ = get_dataloaders(config.LOW_DATA_DIR, config.IMAGE_SIZE, config.BATCH_SIZE_GAN, config.BATCH_SIZE_CLF)
    validate_structure(real_loader=test_loader)
