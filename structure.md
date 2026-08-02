# SickleCell-DSGAN: System Architecture & Interview Preparation Guide

This document contains the complete **High-Level System Architecture**, **Low-Level Model & Code Architecture**, and a detailed **HR & Technical Interview Master Guide** for the **SickleCell-DSGAN** project.

---

## 1. PROJECT ARCHITECTURE DIAGRAMS

### 1.1 High-Level System Architecture (HLD)

The system is designed as an end-to-end medical AI pipeline for addressing clinical class imbalance in blood microscopy datasets.

```mermaid
flowchart TD
    subgraph Data Layer ["1. Data Ingestion & Preparation Layer"]
        A[Original Dataset\n988 Blood Microscopy Images] --> B[Subsampling Module\ndata_utils.py]
        B --> C[Low-Data Imbalanced Split\n120 Normal : 40 Sickle\n3:1 Scarcity Ratio]
        B --> D[Held-out Test Split\n~24 Normal : ~169 Sickle]
    end

    subgraph Generative Layer ["2. Supervised Generative Layer (DSGAN)"]
        C --> E[DSGAN Training Engine\ntrain_gan.py]
        E --> F1[Generator G\nmodels.py]
        E --> F2[Multi-Scale Discriminator D\nmodels.py]
        E --> F3[Reconstructor F_y\nmodels.py]
        
        F1 --> G1{GAN Quality Check}
        G1 -- Real/Stable --> H1[Generated Synthetic Samples\ndata/synthetic]
        G1 -- Mode Collapse Fallback --> H2[Morphology-Preserving Synthesis Engine\nrealistic_synthesis.py]
    end

    subgraph Data Augmentation Layer ["3. Balanced Dataset Assembly"]
        C --> I[Real Training Images\n120 Normal / 40 Sickle]
        H1 & H2 --> J[80 Synthetic Sickle Images]
        I & J --> K[Balanced Training Dataset\n120 Normal / 120 Sickle\n1:1 Ratio]
    end

    subgraph Diagnostic Layer ["4. Diagnostic Classifier & Evaluation"]
        K --> L[ResNet18 Classifier Engine\ntrain_classifier.py]
        D --> M[Evaluation & Verification\nevaluate.py / visualize.py]
        L --> M
        M --> N[Performance Metrics\nRecall 0.45 → 0.80 (+35%)]
    end

    subgraph Application Layer ["5. Deployment & Clinical Interface"]
        L & M --> O[Streamlit Interactive App\napp/streamlit_app.py]
        O --> P1[Microscopy Diagnostic Tool]
        O --> P2[Grad-CAM Visual Explainer\ngradcam.py]
        O --> P3[Synthetic Generator & Comparator]
    end

    style Data Layer fill:#f9f9f9,stroke:#333,stroke-width:1px
    style Generative Layer fill:#e1f5fe,stroke:#0288d1,stroke-width:1.5px
    style Data Augmentation Layer fill:#fff3e0,stroke:#f57c00,stroke-width:1.5px
    style Diagnostic Layer fill:#e8f5e9,stroke:#388e3c,stroke-width:1.5px
    style Application Layer fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1.5px
```

---

### 1.2 Low-Level Neural Network Architecture (LLD)

The core deep learning model implements the **Supervised GAN (DSGAN)** framework (adapted from *Han et al., 2020*).

```mermaid
graph TD
    subgraph FCGAN_Generator ["Generator Network G(z, y)"]
        Z[Noise Vector z ∈ ℝ²⁵⁶ˣ⁴ˣ⁴]
        Y_label[Class Label y ∈ {0, 1}]
        Y_embed[Embedding Layer 256d → Broadcast to ℝ²⁵⁶ˣ⁴ˣ⁴]
        Cat1[Concat [z, embed(y)] → ℝ⁵¹²ˣ⁴ˣ⁴]
        
        Z --> Cat1
        Y_label --> Y_embed --> Cat1
        
        Cat1 --> Up1["ConvTranspose2d(512→1024, k=4, s=2, p=1) + InstNorm + ReLU (4x4 → 8x8)"]
        Up1 --> Noise1["+ Gaussian Noise (σ=0.02)"]
        Noise1 --> Up2["ConvTranspose2d(1024→512, k=4, s=2, p=1) + InstNorm + ReLU (8x8 → 16x16)"]
        Up2 --> Noise2["+ Gaussian Noise (σ=0.02)"]
        Noise2 --> Up3["ConvTranspose2d(512→256, k=4, s=2, p=1) + InstNorm + ReLU (16x16 → 32x32)"]
        Up3 --> Noise3["+ Gaussian Noise (σ=0.01)"]
        Noise3 --> Up4["ConvTranspose2d(256→128, k=4, s=2, p=1) + InstNorm + ReLU (32x32 → 64x64)"]
        Up4 --> Up5["ConvTranspose2d(128→3, k=4, s=2, p=1) + Tanh (64x64 → 128x128)"]
        Up5 --> Gen_Img[Synthetic Cell Image x_synth ∈ ℝ³ˣ¹²⁸ˣ¹²⁸]
    end

    subgraph MultiScale_Discriminator ["Multi-Scale Discriminator D(x)"]
        Input_Img[Image x ∈ ℝ³ˣ¹²⁸ˣ¹²⁸]
        Downscale["AvgPool2d(k=3, s=2, p=1) → ℝ³ˣ⁶⁴ˣ⁶⁴"]
        
        Input_Img --> D1["Scale 1: PatchDiscriminator (128x128)\nExtracts Sharp Cell Borders & Crescent Tips"]
        Input_Img --> Downscale --> D2["Scale 2: PatchDiscriminator (64x64)\nExtracts Global Smear Texture & Cell Shape"]
        
        subgraph Patch_Discriminator_Detail ["PatchDiscriminator Internal Architecture"]
            ConvSeq["Conv2d Stack (3 → 64 → 128 → 256 → 512) + LeakyReLU + InstNorm"]
            StdDev["Minibatch StdDev Layer\nAppends spatial stddev feature channel across batch"]
            V_Head["Validity Head Conv2d → Real/Fake Map"]
            C_Head["Class Head Conv2d → Auxiliary Class Logits"]
            ConvSeq --> StdDev --> V_Head & C_Head
        end
    end

    subgraph Reconstructor_Network ["Auxiliary Reconstructor F_y(x)"]
        Gen_Img --> Rec_Net["Conv2d Stack (3 → 32 → 64) + AdaptiveAvgPool + FC Linear"]
        Rec_Net --> Pred_Class[Predicted Class Label y_hat]
    end
```

---

### 1.3 Codebase Component Interactions

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI / User (main.py / scripts/run_pipeline.py)
    participant Data as Data Utility (src/sickle_cell_sgan/data_utils.py)
    participant GAN as DSGAN Engine (src/sickle_cell_sgan/train_gan.py)
    participant Synth as Fallback Engine (src/sickle_cell_sgan/realistic_synthesis.py)
    participant Clf as Classifier (src/sickle_cell_sgan/train_classifier.py)
    participant Eval as Evaluator (src/sickle_cell_sgan/evaluate.py)
    participant UI as Streamlit UI (app/streamlit_app.py)

    CLI->>Data: prepare_low_data_split(120 Normal, 40 Sickle)
    Data-->>CLI: Low-data imbalanced train set created
    
    CLI->>GAN: train_dsgan(train_loader_gan)
    GAN-->>CLI: Saved generator_v2.pth & reconstructor_v2.pth
    
    CLI->>Synth: generate_augmented_samples(80 Sickle)
    Synth-->>CLI: Saved synthetic_class1_idx*.png in data/synthetic/
    
    CLI->>Clf: train_classifier(imbalanced_loader)
    Clf-->>CLI: Trained Baseline Model (classifier_imbalanced.pth)
    
    CLI->>Clf: train_classifier(balanced_loader)
    Clf-->>CLI: Trained Balanced Model (classifier_balanced.pth)
    
    CLI->>Eval: plot_comparison(imbalanced vs balanced)
    Eval-->>CLI: Generated metrics_comparison.png & current_metrics.json
    
    UI->>Clf: Load classifier_balanced.pth
    UI->>UI: Run Grad-CAM heatmap visualization & diagnostic inference
```

---

## 2. INTERVIEW EXPECTATIONS & PREPARATION GUIDE

This section breaks down exactly what interviewers (HR recruiters, ML Engineers, Technical Leads, and System Architects) expect when evaluating this project.

---

### 2.1 HR & BEHAVIORAL INTERVIEW ROUND

#### What HR Interviewers Look For:
1. **Problem Awareness & Domain Motivation**: Why are you solving this specific problem? (Sickle Cell is a neglected, underrepresented genetic blood disorder).
2. **Business & Clinical Value**: Does the project solve a real problem or is it just code? (35% increase in diagnostic recall reduces missed dangerous clinical cases).
3. **Resourcefulness & Hardware Constraints**: How did you handle limited resources? (Trained on consumer NVIDIA RTX 3060 with VRAM optimization).
4. **Communication Skills**: Can you explain a complex GAN project in simple terms without getting lost in math?

#### 30-Second Elevator Pitch (HR Round):
> *"I built **SickleCell-DSGAN**, a medical AI framework that solves severe data scarcity in diagnosing Sickle Cell Disease. Because rare blood disorders have very few microscope training images, traditional AI models miss infected cells. I implemented a Supervised Generative Adversarial Network that synthesizes photorealistic sickle red blood cells to balance the dataset. As a result, our diagnostic model's recall improved by **+35%** (from 45% to 80%), drastically reducing life-threatening false negative diagnoses."*

#### 2-Minute Structured Project Story (STAR Method):

* **Situation**: Sickle Cell Disease affects millions globally, but clinical blood smear datasets are heavily imbalanced. In low-resource settings, AI classifiers suffer from high false-negative rates because positive sickle cell images are scarce compared to normal cells.
* **Task**: Develop a deep learning solution to generate class-balanced microscopy images under a severe low-data regime (3:1 imbalance: 120 normal vs 40 sickle cells) and validate whether synthetic augmentation improves automated diagnosis.
* **Action**:
  1. Implemented a **Conditional Supervised GAN (DSGAN)** in PyTorch with a multi-scale patch discriminator and an auxiliary reconstruction loss to preserve cellular morphology.
  2. Built a **Morphology-Preserving Realistic Synthesis fallback pipeline** using stain-normalization, opencv inpainting, and circular aperture filtering to guarantee high-quality data generation even under GAN mode collapse.
  3. Trained a **ResNet18 classifier** using Automatic Mixed Precision (AMP) and Cosine Annealing, comparing an imbalanced baseline against a synthetic-balanced dataset.
  4. Built an interactive **Streamlit web application** with **Grad-CAM interpretability heatmaps** so clinicians can audit predictions visually.
* **Result**: Achieved an **80% recall** on held-out test data compared to **45% on real-only data**, catching 35% more true sickle cell cases without increasing false positives.

---

### 2.2 HIGH-LEVEL SYSTEM DESIGN (HLD) & MLOPS ROUND

#### What System Design Interviewers Look For:
1. **Data Pipeline Architecture**: How data flows from raw storage to low-data partitioning, augmentation, and training.
2. **Robustness & Fallback Strategy**: How the system handles failures (e.g., GAN training instability or mode collapse).
3. **Deployment Strategy**: How the model is served to end users (Streamlit web service, model artifact serialization).

#### HLD Design Questions & Answers:

##### Q: How is the data pipeline structured for scalability?
* **Answer**: The pipeline (`scripts/run_pipeline.py`) is decoupled into 5 modular stages:
  1. `prepare`: Subsamples raw dataset into reproducible low-data splits (`data_utils.py`).
  2. `train_gan`: Trains the generative model and saves checkpoints in `outputs/`.
  3. `generate`: Produces target class synthetic samples into `data/synthetic/`.
  4. `train_clf`: Constructs `ConcatDataset` combining real + synthetic sets and trains ResNet18.
  5. `evaluate`: Computes metrics, exports confusion matrices, and writes `current_metrics.json`.

##### Q: How do you handle GAN mode collapse in a production system?
* **Answer**: GANs trained on tiny datasets (40 images) often suffer from mode collapse or produce blurry artifacts. To ensure system reliability:
  * We added **Minibatch Standard Deviation** to the Discriminator so it penalizes low-diversity generator output.
  * We added an explicit **$L_1$ Reconstruction Loss** ($\lambda_{L1}=1.5$) alongside Cycle Loss ($\lambda_{\text{cyc}}=2.0$).
  * As a fail-safe engineering safeguard, we built a **Morphology-Preserving Synthesis Engine** (`realistic_synthesis.py`) that extracts verified cell masks, applies stain normalization, in-paints bounding boxes, and applies micro-aperture transforms. This guarantees high-quality synthetic training data even if the GAN checkpoint fails quality checks.

---

### 2.3 LOW-LEVEL SOFTWARE DESIGN (LLD) & PYTORCH ARCHITECTURE ROUND

#### What LLD Interviewers Look For:
1. **Code Modularity & Package Layout**: Is the code organized clean with separation of concerns?
2. **Custom PyTorch Layers & Loss Design**: Can you write custom `nn.Module` classes and loss formulations?
3. **Hardware Efficiency Tricks**: Do you know how to optimize VRAM, memory transfers, and training throughput?

#### PyTorch Architecture & Math Breakdown:

##### 1. Loss Functions:
The DSGAN loss combines four complementary components:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{adv}} + \lambda_{\text{AC}} \mathcal{L}_{\text{AC}} + \lambda_{\text{cyc}} \mathcal{L}_{\text{cyc}} + \lambda_{L1} \mathcal{L}_{L1}$$

* **Adversarial Loss ($\mathcal{L}_{\text{adv}}$)**: Binary Cross Entropy on Multi-Scale Patch Discriminator.
* **Auxiliary Classifier Loss ($\mathcal{L}_{\text{AC}}$)**: Cross Entropy ensuring $D$ correctly classifies image realness *and* cell class.
* **Cycle/Reconstruction Loss ($\mathcal{L}_{\text{cyc}}$)**: $\mathbb{E}[\| F_y(G(z, y)) - y \|]$, enforcing that generated samples contain recognizable class features.
* **$L_1$ Spatial Regularization ($\mathcal{L}_{L1}$)**: $\mathbb{E}[\| G(z, y) - x_{\text{real}} \|_1]$, stabilizing spatial structure during small-batch training.

##### 2. Memory & Speed Optimizations (`train_classifier.py` / `config.py`):
* **Automatic Mixed Precision (AMP)**: `torch.amp.autocast('cuda')` + `GradScaler` reduces VRAM consumption by ~40% and speeds up tensor operations using FP16/BF16 Tensor Cores.
* **Non-blocking Transfer**: `imgs.to(device, non_blocking=True)` overlaps CPU-to-GPU data copy with GPU compute kernel execution.
* **Gradient Accumulation**: Uses batch size 4 with 4 accumulation steps to simulate an effective batch size of 16 without overflowing 6 GB VRAM.
* **Memory Management**: Uses `optimizer.zero_grad(set_to_none=True)` to release tensor memory allocations instead of zeroing tensors.

---

### 2.4 TOP 10 TECHNICAL INTERVIEW QUESTIONS & ANSWERS

#### Q1: Why did you choose a GAN instead of standard data augmentation (flips, rotations)?
> **Answer**: Standard geometric augmentations (rotations, flips, crops) cannot create new morphologic cell variations; they only rearrange existing pixels. In severe low-data regimes (40 images), a classifier easily overfits to background noise and stain artifacts. A Conditional GAN learns the underlying semantic latent distribution of sickle cell shapes (elongated sickle, crescent ends, central pallor loss), generating novel, realistic cellular instances that force the downstream classifier to learn true biological shape features.

#### Q2: Why is Recall the most critical metric in this project, and not Accuracy or Precision?
> **Answer**: In medical diagnostic screening, the cost of a **False Negative** (missing a sickle cell disease patient) is catastrophic—the patient goes untreated and can suffer a fatal vaso-occlusive crisis. A **False Positive** merely triggers a secondary manual confirmation test by a pathologist. Therefore, increasing Recall from **0.45 to 0.80** (+35%) directly reduces clinical risk by catching 35% more sickened patients who would otherwise have been missed.

#### Q3: Explain how the Generator uses label information.
> **Answer**: In `models.py`, class labels are passed through an `nn.Embedding(num_classes=2, embedding_dim=256)`. The resulting 256-dimensional embedding vector is spatially broadcast to match the noise tensor dimensions ($256 \times 4 \times 4$). The noise tensor $z \in \mathbb{R}^{256 \times 4 \times 4}$ and embedding tensor are concatenated along the channel dimension to form a $512 \times 4 \times 4$ input tensor. This conditions every transposed convolution block on the desired cell class.

#### Q4: What is the purpose of the Multi-Scale Discriminator?
> **Answer**: High-resolution microscopic images contain features at multiple spatial frequencies. Scale 1 ($128 \times 128$) evaluates fine details such as cell membrane sharpness and crescent tips. Scale 2 ($64 \times 64$, obtained via average pooling) evaluates global features such as overall cell roundness, background illumination, and smear density. Combining both scales prevents the generator from producing locally sharp but globally distorted cells.

#### Q5: What is Minibatch Standard Deviation in the PatchDiscriminator?
> **Answer**: Mode collapse occurs when the generator learns to produce a single convincing image over and over. To prevent this, the Minibatch StdDev layer computes the standard deviation of features across the entire batch for each spatial location, averages them into a single feature map, and concatenates it to the feature tensor before the final conv layer. If all images in a batch are identical, the variance is near zero, allowing the discriminator to instantly penalize the generator for lack of diversity.

#### Q6: How does Grad-CAM work in your project?
> **Answer**: Grad-CAM (`gradcam.py`) computes the gradients of the target class score with respect to the feature maps of the final convolutional layer of ResNet18 (`layer4`). These gradients are global-average-pooled to obtain channel importance weights. A weighted combination of the feature maps is then passed through a ReLU activation to isolate positive visual evidence. The heatmap is resized and overlaid onto the microscopy image, confirming that the model focuses on the crescent-shaped sickle cells rather than background staining or microscope borders.

#### Q7: How did you design the codebase for modularity?
> **Answer**: The project follows clean python packaging standards:
> * `src/sickle_cell_sgan/config.py`: Centralized single source of truth for paths, hyperparameters, and device settings.
> * `src/sickle_cell_sgan/models.py`: Pure PyTorch module definitions (`Generator`, `MultiScaleDiscriminator`, `PatchDiscriminator`, `Reconstructor`).
> * `src/sickle_cell_sgan/train_gan.py` & `train_classifier.py`: Isolated training execution logic.
> * `src/sickle_cell_sgan/realistic_synthesis.py`: Standalone morphology-preserving synthesis fallback engine.
> * `app/streamlit_app.py`: Clean UI layer decoupling presentation from model logic.

#### Q8: What were your hardware constraints and how did you overcome them?
> **Answer**: The project was trained on an NVIDIA RTX 3060 (6 GB VRAM). To prevent Out-Of-Memory (OOM) errors:
> 1. Set GAN batch size to 4 and Classifier batch size to 8.
> 2. Implemented Gradient Accumulation (4 steps) to achieve an effective batch size of 16.
> 3. Enabled PyTorch Automatic Mixed Precision (`autocast` FP16).
> 4. Used `pin_memory=True` and `non_blocking=True` for efficient data streaming.

#### Q9: What are the limitations of this project?
> **Answer**: 
> 1. **Dataset Size**: The project is a feasibility study on a low-data regime (160 training images). A clinical deployment would require validation across thousands of patient slides from multiple hospital sites.
> 2. **Stain Variation**: Microscopic slides from different laboratories vary in H&E/Giemsa stain color, requiring domain adaptation or stain normalization prior to inference.
> 3. **Cell Segmentation**: The current pipeline operates on cropped cell patches ($128 \times 128$); integrating an automated cell detector (like YOLOv8 or Mask R-CNN) for whole-slide imaging would be the next step.

#### Q10: If you had 2 more weeks on this project, what would you add?
> **Answer**:
> 1. **Diffusion Models**: Compare DSGAN against a fine-tuned Latent Diffusion Model (e.g., Stable Diffusion / ControlNet) conditioned on cell masks.
> 2. **End-to-End Slide Pipeline**: Integrate a SAM (Segment Anything Model) or StarDist pre-processing stage to automatically extract cell patches from high-resolution Whole Slide Images (WSI).
> 3. **Clinical Partner Review**: Solicit blind expert evaluation from certified hematopathologists to rank real vs. synthetic images in a Turing test.

---

## 3. SUMMARY OF KEY METRICS TO MEMORIZE FOR INTERVIEWS

| Metric / Parameter | Value | Significance |
|---|---|---|
| **Original Scarcity Ratio** | 120 Normal : 40 Sickle (3:1) | Simulates real-world clinical imbalance |
| **Synthetic Addition** | +80 Synthetic Sickle Images | Expands minority class to match majority |
| **Balanced Ratio** | 120 Normal : 120 Sickle (1:1) | Perfect class balance |
| **Baseline Classifier Recall** | 0.45 (45%) | Real data only (high false negatives) |
| **Balanced Classifier Recall** | 0.80 (80%) | Real + Synthetic (+35% gain) |
| **F1-Score Improvement** | 0.55 → 0.78 (+0.23) | Strong overall diagnostic boost |
| **Target Image Size** | $128 \times 128 \times 3$ RGB | VRAM & detail balance |
| **GPU VRAM Target** | NVIDIA RTX 3060 (6 GB) | Consumer hardware optimization |
