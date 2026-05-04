"""
Configuration for Sickle Cell DSGAN Project
=============================================
All hyperparameters, paths, and hardware settings in one place.
"""

import os
import torch

# ── Paths ──────────────────────────────────────────────────────────────────────
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, '..', '..'))

DATA_ROOT = r'G:\Sickle Cell Disease Dataset'
LOW_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'low_data')
SYNTHETIC_DIR = os.path.join(PROJECT_ROOT, 'data', 'synthetic')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
SAMPLE_DIR = os.path.join(OUTPUT_DIR, 'samples')

for d in [OUTPUT_DIR, SYNTHETIC_DIR, LOW_DATA_DIR, SAMPLE_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Hardware ───────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

USE_AMP = torch.cuda.is_available()
USE_COMPILE = False  # Triton backend is Linux-only
NUM_WORKERS = 1 if torch.cuda.is_available() else 0
PIN_MEMORY = torch.cuda.is_available()
PERSISTENT_W = torch.cuda.is_available()

# ── Classes ────────────────────────────────────────────────────────────────────
CLASS_NAMES = ['NORMAL', 'SICKLE_CELL']
NUM_CLASSES = 2

# ── Low-Data Regime ────────────────────────────────────────────────────────────
NUM_NORMAL_TRAIN = 120
NUM_SICKLE_TRAIN = 40

# ── Image Parameters ──────────────────────────────────────────────────────────
IMAGE_SIZE = 128
CHANNELS = 3

# ── Batch Sizes (VRAM-Optimized) ──────────────────────────────────────────────
BATCH_SIZE_GAN = 4
BATCH_SIZE_CLF = 8
GRAD_ACCUM_STEPS = 4

# ── GAN Architecture ──────────────────────────────────────────────────────────
Z_DIM = 256
Z_SPATIAL = 4
GEN_FEATURES = 64
DISC_FEATURES = 64

# ── GAN Training ──────────────────────────────────────────────────────────────
EPOCHS_GAN = 50
LR_GAN = 0.0001
BETA1 = 0.5
BETA2 = 0.999
LR_DECAY_EPOCH = 20
LR_DECAY_GAMMA = 0.5

# ── GAN Loss Weights ──────────────────────────────────────────────────────────
LAMBDA_REG = 5.0
LAMBDA_CYC = 2.0
LAMBDA_L1 = 1.5

# ── Synthetic Data Generation ─────────────────────────────────────────────────
NUM_SYNTHETIC_SICKLE = 80
SYNTHETIC_IMAGE_SIZE = 256

# ── Classifier Training ──────────────────────────────────────────────────────
EPOCHS_CLF = 40
CLF_LR = 0.0001
CLF_WEIGHT_DECAY = 1e-5
