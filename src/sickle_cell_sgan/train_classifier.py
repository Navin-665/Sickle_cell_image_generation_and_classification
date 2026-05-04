"""
Classifier Training (ResNet18)
===============================
- build_classifier:     Load pretrained ResNet18, replace final FC layer for 2 classes
- train_classifier:     Train with AMP, cosine LR, save best F1 model
- evaluate_classifier:  Compute accuracy, F1, precision, recall, confusion matrix
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from torchvision import models
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, classification_report)
import numpy as np

from . import config


def build_classifier():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, config.NUM_CLASSES)
    model = model.to(config.DEVICE)
    if config.USE_COMPILE:
        print("[*] Compiling classifier with torch.compile...")
        model = torch.compile(model, mode='reduce-overhead')
    return model


def train_classifier(train_loader, test_loader, suffix=''):
    model     = build_classifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),
                           lr=config.CLF_LR, weight_decay=config.CLF_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS_CLF)

    # AMP GradScaler
    scaler = GradScaler('cuda', enabled=config.USE_AMP)

    best_f1 = 0
    history = {'train_loss': [], 'test_acc': [], 'test_f1': [],
               'test_precision': [], 'test_recall': []}

    print(f"[*] Training classifier [{suffix}] on {config.DEVICE}")
    print(f"    AMP={config.USE_AMP}  batch={config.BATCH_SIZE_CLF}  "
          f"workers={config.NUM_WORKERS}  pin={config.PIN_MEMORY}")
    print(f"    Train samples: {len(train_loader.dataset)} | "
          f"Test samples: {len(test_loader.dataset)}")

    for epoch in range(config.EPOCHS_CLF):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader,
                    desc=f"CLF-{suffix} E{epoch+1}/{config.EPOCHS_CLF}",
                    leave=False, dynamic_ncols=True)
        for imgs, labels in pbar:
            # non_blocking: overlap CPU→GPU transfer with GPU compute
            imgs   = imgs.to(config.DEVICE, non_blocking=True)
            labels = labels.to(config.DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda', enabled=config.USE_AMP):
                outputs = model(imgs)
                loss    = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        scheduler.step()

        # Evaluate
        metrics = evaluate_classifier(model, test_loader)
        history['train_loss'].append(train_loss / len(train_loader))
        history['test_acc'].append(metrics['accuracy'])
        history['test_f1'].append(metrics['f1'])
        history['test_precision'].append(metrics['precision'])
        history['test_recall'].append(metrics['recall'])

        vram_str = ""
        if torch.cuda.is_available():
            used  = torch.cuda.memory_allocated() / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            vram_str = f" | VRAM {used:.1f}/{total:.1f}GB"

        print(f"[{suffix}] E{epoch+1:02d}: Acc={metrics['accuracy']:.4f} | "
              f"F1={metrics['f1']:.4f} | P={metrics['precision']:.4f} | "
              f"R={metrics['recall']:.4f} | LR={scheduler.get_last_lr()[0]:.6f}{vram_str}")

        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            # Unwrap compiled model before saving
            m_save = model._orig_mod if hasattr(model, '_orig_mod') else model
            torch.save(m_save.state_dict(),
                       os.path.join(config.OUTPUT_DIR, f'classifier_{suffix}.pth'))
            print(f"    -> Saved best model (F1={best_f1:.4f})")

    # Final evaluation
    print(f"\n[*] Final evaluation [{suffix}]:")
    final_metrics = evaluate_classifier(model, test_loader, detailed=True)
    return history, final_metrics


def evaluate_classifier(model, test_loader, detailed=False):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad(), autocast('cuda', enabled=config.USE_AMP):
        for imgs, labels in test_loader:
            imgs = imgs.to(config.DEVICE, non_blocking=True)
            outputs = model(imgs)
            probs   = torch.softmax(outputs, dim=1)
            preds   = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    metrics = {
        'accuracy':  accuracy_score(all_labels, all_preds),
        'f1':        f1_score(all_labels, all_preds, average='binary',
                              pos_label=1, zero_division=0),
        'precision': precision_score(all_labels, all_preds, average='binary',
                                     pos_label=1, zero_division=0),
        'recall':    recall_score(all_labels, all_preds, average='binary',
                                  pos_label=1, zero_division=0),
        'confusion': confusion_matrix(all_labels, all_preds),
        'y_true':    np.array(all_labels),
        'y_pred':    np.array(all_preds),
        'y_prob':    np.array(all_probs),
    }

    if detailed:
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds,
                                    target_names=config.CLASS_NAMES, digits=4))
        print(f"Confusion Matrix:\n{metrics['confusion']}")

    return metrics
