# 🔬 SickleCell-DSGAN: Medical AI for Low-Data Regimes

<div align="center">
  <img src="working_images/problem_statement_image.png" alt="Sickle Cell Problem Statement" width="100%" />
</div>

> **A Supervised Generative Adversarial Network (DSGAN) framework designed to synthesize class-balanced medical imagery and improve automated diagnosis of Sickle Cell Disease under severe data scarcity.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌟 Executive Summary

**The Problem:** Sickle Cell Disease (SCD) affects millions globally, but clinical blood smear datasets are heavily imbalanced. In low-resource settings, AI classifiers suffer from high false-negative rates because positive sickle cell images are scarce compared to normal cells.

**The Solution:** SickleCell-DSGAN is an end-to-end medical AI pipeline that implements a **Conditional Supervised GAN (DSGAN)** to generate morphologically accurate, synthetic sickle red blood cells. 

**The Impact:** By balancing a severe 3:1 low-data regime (120 Normal vs. 40 Sickle cells) to a 1:1 ratio using synthetic data, our downstream ResNet18 diagnostic model achieved an **80% recall** (up from 45%). This **+35% improvement** dramatically reduces life-threatening false negative diagnoses without increasing false positives.

---

## 🖥️ How It Works: Interactive Application

We provide a Streamlit-based clinical interface that allows medical professionals to interact with both the generative engine and the diagnostic classifier.

### 1. Application Dashboard
The interactive dashboard provides access to synthetic image generation, model training metrics, and diagnostic cell classification.

<div align="center">
  <img src="working_images/when runs app first idle page.png" alt="App Dashboard" width="80%" />
</div>

### 2. Synthetic Morphology Generation
Our DSGAN model acts as a robust data augmentation engine, capable of generating highly realistic blood smear microscopy patches.

* **Normal Cell Generation:**
<div align="center">
  <img src="working_images/normal cells image generation output .png" alt="Normal Cell Synthesis" width="80%" />
</div>

* **Sickle Cell Generation:**
<div align="center">
  <img src="working_images/sickle cells image generation output .png" alt="Sickle Cell Synthesis" width="80%" />
</div>

### 3. Diagnostic Inference with Explainability
Users can upload single-cell crops to our balanced ResNet18 model to receive a diagnostic prediction. To ensure clinical trust, the model outputs **Grad-CAM interpretability heatmaps**, revealing exactly which morphological features (like crescent tips) the model focused on.

* **Diagnosing a Normal Cell:**
<div align="center">
  <img src="working_images/input cell classification of normal cell.png" alt="Normal Cell Classification" width="80%" />
</div>

* **Diagnosing a Sickle Cell:**
<div align="center">
  <img src="working_images/input cell classification.png" alt="Sickle Cell Classification" width="80%" />
</div>

---

## 🏗️ System Architecture

### 1. High-Level Data Pipeline

The pipeline is decoupled into modular stages: Data Preparation, Generative Augmentation, Diagnostic Classification, and Interactive Evaluation.

**Data Augmentation Strategy:** Initially, we have a highly imbalanced dataset of 120 Normal cell images and 40 Sickle cell images (a 3:1 ratio). We use the DSGAN to generate 80 synthetic Sickle cell images, which brings our training set to a perfectly balanced 1:1 ratio (120 Normal and 120 Sickle).

```mermaid
flowchart TD
    subgraph Data Layer ["1. Data Ingestion & Preparation"]
        B["Low-Data Imbalanced Split<br>120 Normal : 40 Sickle<br>3:1 Scarcity Ratio"]
        D["Held-out Test Split<br>~24 Normal : ~169 Sickle"]
    end

    subgraph Generative Layer ["2. Supervised Generative Layer (DSGAN)"]
        B --> E["DSGAN Training Engine"]
        E --> F1["Generator G"]
        E --> F2["Multi-Scale Discriminator D"]
        E --> F3["Reconstructor F_y"]
        
        F1 --> G1{"GAN Quality Check"}
        G1 -- Real/Stable --> H1["Generated Synthetic Samples"]
        G1 -- Mode Collapse Fallback --> H2["Morphology-Preserving Synthesis Engine"]
    end

    subgraph Data Augmentation Layer ["3. Balanced Dataset Assembly"]
        B --> I["Real Training Images"]
        H1 & H2 --> J["80 Synthetic Sickle Images"]
        I & J --> K["Balanced Training Dataset<br>120 Normal / 120 Sickle<br>1:1 Ratio"]
    end

    subgraph Diagnostic Layer ["4. Diagnostic Classifier & Evaluation"]
        K --> L["ResNet18 Classifier Engine"]
        D --> M["Evaluation & Verification"]
        L --> M
        M --> N["Performance Metrics<br>Recall 0.45 → 0.80 (+35%)"]
    end

    style Data Layer fill:#f9f9f9,stroke:#333,stroke-width:1px
    style Generative Layer fill:#e1f5fe,stroke:#0288d1,stroke-width:1.5px
    style Data Augmentation Layer fill:#fff3e0,stroke:#f57c00,stroke-width:1.5px
    style Diagnostic Layer fill:#e8f5e9,stroke:#388e3c,stroke-width:1.5px
```

### 2. Generative Adversarial Network (DSGAN)

Adapted from *Han et al. (2020)*, the system employs a Conditional GAN where both Generator and Discriminator are conditioned on class labels, ensuring class-specific synthesis. It utilizes a **Multi-Scale Patch Discriminator** to capture both global cell shape and local smear texture, alongside an **Auxiliary Reconstructor** to preserve clinical morphology.

**GAN Training Progression & Evidence:**
During training, the generator evolves from producing pure noise to rendering morphologically sound blood cells.

<div align="center">
  <img src="working_images/generator output progression.png" alt="GAN Training Progression" width="80%" />
</div>
<br/>
<div align="center">
  <img src="working_images/gan evidence.png" alt="GAN Training Evidence" width="80%" />
</div>

---

## 📊 Model Performance & Metrics

We evaluate the impact of our DSGAN augmentation strategy by comparing a baseline ResNet18 model trained strictly on the imbalanced low-data regime versus one trained on the synthetic-balanced dataset.

### 1. Classification Metrics Comparison
The synthetic data augmentation leads to a significant increase in Recall (catching 35% more true positive sickle cells) without drastically compromising Precision.

<div align="center">
  <img src="working_images/metrics_comparison.png" alt="Metrics Comparison" width="80%" />
</div>

### 2. Confusion Matrices
The confusion matrix reveals that the balanced dataset significantly reduces False Negatives, the most critical error type in medical screening.

<div align="center">
  <img src="working_images/confusion_matrices.png" alt="Confusion Matrices" width="80%" />
</div>

### 3. Real vs. Synthetic Morphology Check
A side-by-side comparison confirms that our generator successfully replicates the distinct morphology of crescent-shaped sickle cells while maintaining realistic background smear textures.

<div align="center">
  <img src="working_images/real_vs_synthetic.png" alt="Real vs Synthetic" width="80%" />
</div>

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch 2.0+ (CUDA recommended for training)

### Installation
```powershell
# Clone the repository
git clone https://github.com/Navin-665/Sickle_cell_image_generation_and_classification.git
cd sickle-cell-sgan

# Install dependencies
py -3 -m pip install -r requirements.txt
```

### Running the Pipeline

The project provides modular entry points for every stage:

**1. Generate Synthetic Training Images:**
```powershell
py -3 main.py --stage generate
```

**2. Train Diagnostic Classifiers:**
*(Trains baseline imbalanced model vs. synthetic-balanced model)*
```powershell
py -3 main.py --stage train_clf
```

**3. Run the Full End-to-End Pipeline:**
```powershell
py -3 main.py --stage all
```

**4. Launch the Interactive Web App:**
```powershell
py -3 -m streamlit run app.py
```

### Rebuilding from Source Dataset
To rebuild the exact low-data split from the original Kaggle dataset:
```powershell
py -3 main.py --stage all --data_root "G:\Sickle Cell Disease Dataset"
```

---

## 📁 Project Structure

```text
sickle-cell-sgan/
├── app/                         # Streamlit UI implementation with Grad-CAM
├── assets/images/               # Static UI, diagrams, and report assets
├── data/                        # Local datasets (low_data/ and synthetic/)
├── docs/                        # Extensive architecture and research reports
├── outputs/                     # Model checkpoints, evaluation plots, and metrics
├── scripts/                     # CLI entry points and evaluation scripts
├── src/sickle_cell_sgan/        # Main Python package
│   ├── models.py                # DSGAN Generator, Discriminator, Reconstructor
│   ├── train_gan_v2.py          # GAN training loop with MS Discriminator
│   ├── train_classifier.py      # ResNet18 baseline vs balanced training
│   ├── realistic_synthesis.py   # Morphology-preserving fallback pipeline
│   └── gradcam.py               # Interpretability heatmap generator
├── tools/                       # Non-runtime helper material
├── working_images/              # Project execution evidence and UI screenshots
├── main.py                      # Master pipeline compatibility wrapper
├── app.py                       # Streamlit entry point
└── requirements.txt
```

---
*Developed as a research project for sickle-cell microscopy synthesis, class balancing, and diagnosis experiments.*
