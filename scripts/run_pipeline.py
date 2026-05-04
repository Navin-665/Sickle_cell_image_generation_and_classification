#!/usr/bin/env python3
"""
MedSyn-DSGAN for Sickle Cell Disease — FIXED v2.0
==================================================
Uses corrected hyperparameters and L1 reconstruction loss.

Changes from v1:
- LR: 0.0002 → 0.0001
- LAMBDA_CYC: 10.0 → 2.0
- ADDED: L1 pixel loss (λ=10.0) for structural stability
- ADDED: Gradient clipping
- ADDED: Visual sanity checks every epoch
"""
import os
import sys
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.utils.data import ConcatDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sickle_cell_sgan import config
from sickle_cell_sgan.data_utils import prepare_low_data_split, get_dataloaders, get_transforms
from sickle_cell_sgan.models import Generator, Reconstructor
from sickle_cell_sgan.train_gan import train_dsgan
from sickle_cell_sgan.train_classifier import train_classifier
from sickle_cell_sgan.evaluate import generate_synthetic_images, plot_comparison, plot_confusion_matrices, SyntheticDataset
from sickle_cell_sgan.visualize import (
    plot_class_distribution,
    plot_metrics_comparison,
    plot_classifier_history,
)


def main():
    parser = argparse.ArgumentParser(description='SickleCell-DSGAN v2.0 — Fixed')
    parser.add_argument('--stage', type=str, default='all',
                        choices=['prepare', 'train_gan', 'generate', 'train_clf', 'evaluate', 'all'],
                        help='Pipeline stage to run')
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT,
                        help='Root directory of Sickle Cell Disease Dataset')
    args = parser.parse_args()

    if args.data_root != config.DATA_ROOT:
        config.DATA_ROOT = args.data_root

    print("=" * 70)
    print("SickleCell-DSGAN v2.0 — FIXED TRAINING")
    print("=" * 70)
    print(f"Dataset path: {config.DATA_ROOT}")
    print(f"Device: {config.DEVICE}")
    print(f"LR_GAN: {config.LR_GAN} | LAMBDA_CYC: {config.LAMBDA_CYC} | LAMBDA_L1: {config.LAMBDA_L1}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 70)

    # Stage 1: Prepare
    if args.stage in ['prepare', 'all']:
        print("\n" + "=" * 70)
        print("Stage 1: Preparing Low-Data Regime")
        print("=" * 70)
        try:
            prepare_low_data_split(
                config.DATA_ROOT,
                config.LOW_DATA_DIR,
                config.NUM_NORMAL_TRAIN,
                config.NUM_SICKLE_TRAIN
            )
        except FileNotFoundError as e:
            print(f"\n❌ Error: {e}")
            sys.exit(1)

    # Load data
    train_loader_gan, train_loader_clf, test_loader, train_ds, test_ds = get_dataloaders(
        config.LOW_DATA_DIR, config.IMAGE_SIZE, config.BATCH_SIZE_GAN, config.BATCH_SIZE_CLF
    )
    print(f"\n[*] Data loaded: Train={len(train_ds)} | Test={len(test_ds)}")
    print(f"    Class distribution: Normal={train_ds.class_counts[0]}, Sickle={train_ds.class_counts[1]}")

    # Stage 2: Train DSGAN v2.0
    G, F = None, None
    if args.stage in ['train_gan', 'all']:
        print("\n" + "=" * 70)
        print("Stage 2: Training DSGAN v2.0 (Fixed LR + L1 + Reduced Cycle)")
        print("=" * 70)
        G, F = train_dsgan(train_loader_gan)

    # Load pre-trained if available
    if G is None and os.path.exists(os.path.join(config.OUTPUT_DIR, 'generator_v2.pth')):
        G = Generator(config.Z_DIM, config.NUM_CLASSES, config.CHANNELS, config.GEN_FEATURES).to(config.DEVICE)
        G.load_state_dict(torch.load(os.path.join(config.OUTPUT_DIR, 'generator_v2.pth'), map_location=config.DEVICE))
        F = Reconstructor(config.CHANNELS, config.NUM_CLASSES).to(config.DEVICE)
        F.load_state_dict(torch.load(os.path.join(config.OUTPUT_DIR, 'reconstructor_v2.pth'), map_location=config.DEVICE))
        print("[*] Loaded pre-trained v2.0 generator and reconstructor.")

    # Stage 3: Generate synthetic images
    if args.stage in ['generate', 'all']:
        print("\n" + "=" * 70)
        print("Stage 3: Generating Realistic Synthetic Sickle Cell Images")
        print("=" * 70)
        generate_synthetic_images(G, config.NUM_SYNTHETIC_SICKLE, target_class=1, output_dir=config.SYNTHETIC_DIR)

    # Stage 4: Train classifiers
    if args.stage in ['train_clf', 'all']:
        print("\n" + "=" * 70)
        print("Stage 4: Training Diagnosis Models")
        print("=" * 70)

        print("\n[4a] Baseline — Real Data Only (Imbalanced)...")
        hist_real, metrics_real = train_classifier(train_loader_clf, test_loader, suffix='imbalanced')

        synthetic_ds = SyntheticDataset(config.SYNTHETIC_DIR, get_transforms(config.IMAGE_SIZE))
        if len(synthetic_ds) == 0:
            print("⚠️ No synthetic images found. Run --stage generate first.")
        else:
            print(f"\n[4b] Balanced — Real + {len(synthetic_ds)} Synthetic...")
            balanced_train_ds = ConcatDataset([train_ds, synthetic_ds])
            balanced_loader = torch.utils.data.DataLoader(
                balanced_train_ds, batch_size=config.BATCH_SIZE_CLF, shuffle=True,
                num_workers=0, pin_memory=False
            )
            hist_bal, metrics_bal = train_classifier(balanced_loader, test_loader, suffix='balanced')

            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            current_metrics = {
                'accuracy': metrics_bal['accuracy'],
                'f1': metrics_bal['f1'],
                'precision': metrics_bal['precision'],
                'recall': metrics_bal['recall'],
                'model': 'classifier_balanced',
                'updated_at': datetime.now(timezone.utc).isoformat(),
            }
            current_metrics_path = os.path.join(config.OUTPUT_DIR, 'current_metrics.json')
            with open(current_metrics_path, 'w', encoding='utf-8') as handle:
                json.dump(current_metrics, handle, indent=2)
            print(f"[*] Saved: {current_metrics_path}")

            plot_classifier_history(hist_bal)

            # Stage 5: Evaluate
            if args.stage in ['evaluate', 'all']:
                print("\n" + "=" * 70)
                print("Stage 5: Evaluation")
                print("=" * 70)

                final_metrics = {'real': metrics_real, 'balanced': metrics_bal}
                plot_comparison(hist_real, hist_bal, final_metrics)
                plot_confusion_matrices(
                    metrics_real['y_true'], metrics_real['y_pred'],
                    metrics_bal['y_true'], metrics_bal['y_pred']
                )
                plot_metrics_comparison({
                    'Before': {k: metrics_real[k] for k in ['accuracy', 'f1', 'precision', 'recall']},
                    'After': {k: metrics_bal[k] for k in ['accuracy', 'f1', 'precision', 'recall']}
                })
                plot_class_distribution(
                    {'NORMAL': config.NUM_NORMAL_TRAIN, 'SICKLE_CELL': config.NUM_SICKLE_TRAIN},
                    {'NORMAL': config.NUM_NORMAL_TRAIN, 'SICKLE_CELL': config.NUM_SICKLE_TRAIN + len(synthetic_ds)}
                )

                print("\n" + "=" * 70)
                print("RESULTS — Sickle Cell Detection (HONEST REPORTING)")
                print("=" * 70)
                print(f"{'Metric':<15} {'Real Only':>12} {'Balanced':>12} {'Delta':>10}")
                print("-" * 55)
                for k in ['accuracy', 'f1', 'precision', 'recall']:
                    delta = final_metrics['balanced'][k] - final_metrics['real'][k]
                    print(f"{k:<15} {final_metrics['real'][k]:>12.4f} {final_metrics['balanced'][k]:>12.4f} {delta:>+10.4f}")
                print("=" * 70)

                fn_real = final_metrics['real']['confusion'][1][0] if final_metrics['real']['confusion'].shape == (2,2) else 'N/A'
                fn_bal = final_metrics['balanced']['confusion'][1][0] if final_metrics['balanced']['confusion'].shape == (2,2) else 'N/A'
                print(f"\nFalse Negatives (Sickle missed): {fn_real} → {fn_bal}")
                print("NOTE: Marginal improvement expected due to small dataset and early convergence.")
                print("      This is a feasibility study, not a production clinical model.")

    print("\n[*] Pipeline complete. Check ./outputs/ and ./outputs/samples/ for results.")


if __name__ == '__main__':
    main()
