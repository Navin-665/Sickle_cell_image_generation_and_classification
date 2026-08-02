# Sickle Cell SGAN - Interview Preparation Guide

This guide explains the project in interview language. It is based on the actual repository, not only the project report. The key idea is: this is a research prototype for improving sickle-cell image classification under low-data imbalance using supervised/conditional generative modeling and a downstream ResNet18 diagnostic classifier.

## 1. One-Minute Project Pitch

This project addresses a medical computer vision problem: automated sickle-cell detection from blood smear microscopy images when the disease class has limited labeled training data. I simulated a low-data regime by keeping more normal examples than sickle examples, then used a supervised conditional GAN-style pipeline to create class-specific synthetic sickle-cell images. Those synthetic images are added to the classifier training set to reduce class imbalance. Finally, I trained and evaluated a ResNet18 classifier and exposed the workflow through a Streamlit app with prediction probabilities, Grad-CAM heatmaps, generation, and real-vs-synthetic comparison.

The main point is not just generating pretty images. The validation question is: does synthetic class balancing improve diagnostic performance, especially recall for the sickle-cell class? In this codebase, the current balanced classifier metrics are stored in `outputs/current_metrics.json`: accuracy about `85.47%`, F1 about `90.44%`, precision `100%`, and recall about `82.55%`.

## 2. Problem Solved

Medical image datasets are often imbalanced. For sickle-cell disease, the clinically important class is the disease class, and missing a positive case is risky. If a classifier is trained on imbalanced data, it can become biased toward the majority class and produce false negatives.

This project solves that by:

1. Creating a controlled low-data split.
2. Training/generating class-specific synthetic images.
3. Combining real and synthetic sickle images with real normal images.
4. Training a diagnostic classifier.
5. Measuring whether recall, F1, precision, and accuracy improve.
6. Providing Grad-CAM visual explanations in the demo.

## 3. Actual Architecture

```mermaid
flowchart TD
    A[Original microscopy dataset] --> B[prepare_low_data_split]
    B --> C[data/low_data/train NORMAL and SICKLE_CELL]
    B --> D[data/low_data/test NORMAL and SICKLE_CELL]

    C --> E[SickleCellDataset + transforms]
    E --> F[GAN train loader with WeightedRandomSampler]
    E --> G[Classifier train loader]

    F --> H[Generator G: noise + class label to image]
    H --> I[MultiScaleDiscriminator D]
    F --> I
    H --> J[Reconstructor F: image to class label]
    F --> J
    I --> K[Adversarial + class losses]
    J --> L[Cycle/class consistency loss]
    K --> M[generator_v2.pth discriminator_v2.pth]
    L --> M

    M --> N[generate_synthetic_images]
    C --> O[realistic_synthesis fallback/primary reliable path]
    O --> P[data/synthetic synthetic_class1_idx*.png]
    N --> P

    G --> Q[Baseline ResNet18 classifier]
    C --> R[Concat real train + synthetic dataset]
    P --> R
    R --> S[Balanced ResNet18 classifier]
    D --> Q
    D --> S
    Q --> T[Evaluation metrics and confusion matrix]
    S --> T

    S --> U[Streamlit diagnosis]
    U --> V[Prediction + confidence + Grad-CAM]
```

## 4. Repository Map

| Path | Purpose |
|---|---|
| `src/sickle_cell_sgan/config.py` | Central paths, class names, image size, hyperparameters, training constants, hardware settings. |
| `src/sickle_cell_sgan/data_utils.py` | Dataset split creation, PyTorch Dataset, transforms, dataloaders, weighted sampler. |
| `src/sickle_cell_sgan/models.py` | Generator, MultiScaleDiscriminator, PatchDiscriminator, Reconstructor. |
| `src/sickle_cell_sgan/train_gan.py` | DSGAN training loop, adversarial/class/cycle losses, checkpoint and sample saving. |
| `src/sickle_cell_sgan/realistic_synthesis.py` | Reliable morphology-preserving augmentation path used to generate synthetic-looking microscope images. |
| `src/sickle_cell_sgan/evaluate.py` | SyntheticDataset loader, synthetic generation wrapper, evaluation plots. |
| `src/sickle_cell_sgan/train_classifier.py` | ResNet18 construction, classifier training, evaluation metrics. |
| `src/sickle_cell_sgan/gradcam.py` | Grad-CAM implementation for visual interpretability. |
| `src/sickle_cell_sgan/visualize.py` | Plot utilities for class distribution, metrics, confusion matrices, training curves. |
| `scripts/run_pipeline.py` | Main CLI pipeline with stages: prepare, train_gan, generate, train_clf, evaluate, all. |
| `scripts/sanity_check.py` | Visual inspection utility for generated GAN samples. |
| `scripts/edge_validator.py` | Edge and shape validation using Canny edges, Hu moments, eccentricity. |
| `app.py` | Compatibility wrapper to run Streamlit app. |
| `app/streamlit_app.py` | Streamlit UI: summary, diagnosis, generation, comparison. |
| `docs/PROJECT_REPORT.md` | Existing project report and claimed research framing. |
| `data/low_data/` | Prepared train/test image folders. Current local counts differ slightly from config. |
| `data/synthetic/` | Saved synthetic/augmented generated images. |
| `outputs/` | Checkpoints, plots, metrics JSON, sample images. |

## 5. Data Design

The intended original dataset structure is:

```text
Sickle Cell Disease Dataset/
  Negative/Clear/           -> NORMAL
  Positive/Unlabelled/      -> SICKLE_CELL
  Positive/labelled/        -> SICKLE_CELL
```

`prepare_low_data_split()` creates an 80/20 stratified split from the full dataset, then deliberately subsamples the training set to simulate low-data imbalance.

Configured training regime:

| Class | Configured training count |
|---|---:|
| NORMAL | 120 |
| SICKLE_CELL | 40 |

Current local folder counts I found:

| Split | NORMAL | SICKLE_CELL |
|---|---:|---:|
| `data/low_data/train` | 117 | 38 |
| `data/low_data/test` | 30 | 149 |
| `data/synthetic` | 88 total files |

Interview-safe wording: "The configuration targets 120 normal and 40 sickle training images, but the current local prepared folder contains 117 and 38, likely because of available source files or a previous prepared state. The design goal is still a deliberately imbalanced low-data training set."

## 6. Model Details

### Generator

File: `src/sickle_cell_sgan/models.py`

The `Generator` takes spatial noise and a class label. The noise tensor has shape roughly:

```text
batch x Z_DIM x 4 x 4
```

where `Z_DIM = 256` and `Z_SPATIAL = 4`.

The label is passed through `nn.Embedding(num_classes, z_dim)`, expanded spatially to `4 x 4`, and concatenated with the noise. The model then uses transposed convolutions to upsample:

```text
4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128
```

The final activation is `Tanh`, so outputs are in `[-1, 1]`, matching the normalized training images.

Interview phrase: "The generator is conditional because the class label is embedded and concatenated with the latent noise, so the same noise distribution can produce either normal or sickle-cell morphology depending on the target label."

### MultiScaleDiscriminator

File: `src/sickle_cell_sgan/models.py`

`MultiScaleDiscriminator` uses two `PatchDiscriminator` modules:

1. Scale 1 sees the original `128 x 128` image.
2. Scale 2 sees a downsampled `64 x 64` version via average pooling.

Each patch discriminator produces:

1. A real/fake validity map.
2. Class logits for NORMAL vs SICKLE_CELL.

This is similar to an AC-GAN idea because the discriminator does not only decide real/fake; it also predicts the class.

Interview phrase: "The discriminator is multi-scale so it can judge both local texture and broader cell morphology. In microscopy, both matter: texture/stain patterns and global sickle shape."

### PatchDiscriminator

`PatchDiscriminator` is a convolutional discriminator. It uses LeakyReLU activations, InstanceNorm, and a minibatch standard deviation feature before the final heads. The minibatch stddev feature helps expose mode collapse because if all generated samples are too similar, the discriminator can detect low batch diversity.

### Reconstructor

The `Reconstructor` maps an image back to a class label. It is a small convolutional classifier used during GAN training to enforce that generated images still contain recognizable class information. In the code, it contributes to the cycle/class-consistency objective.

Interview phrase: "The reconstructor acts like a semantic constraint. It discourages the generator from making generic blood-smear images that fool the discriminator but do not clearly belong to the requested class."

## 7. Training Losses

The GAN training loop uses:

| Loss | Purpose |
|---|---|
| `BCEWithLogitsLoss` | Real/fake adversarial learning. |
| `CrossEntropyLoss` for discriminator class head | Forces discriminator to classify real and fake images into NORMAL/SICKLE_CELL. |
| `CrossEntropyLoss` for generator class consistency | Encourages generated image to be recognized as the requested class. |
| Reconstructor real loss | Trains reconstructor on real images. |
| Reconstructor fake/cycle loss | Forces generated image to preserve target label. |

Other stability choices:

| Technique | Why |
|---|---|
| Label smoothing | Real targets use 0.9 and fake targets use 0.1 to reduce discriminator overconfidence. |
| Gradient accumulation | `BATCH_SIZE_GAN = 4`, `GRAD_ACCUM_STEPS = 4`, effective batch 16 on limited VRAM. |
| Gradient clipping | Prevents unstable updates. |
| StepLR decay | Reduces learning rate after fixed epochs. |
| AMP for classifier | Speeds training on GPU. |

Important caveat: `config.py` defines `LAMBDA_L1`, and `scripts/run_pipeline.py` mentions L1 in comments/printing, but the current `train_gan.py` does not actually apply an L1 pixel loss. If asked, be honest: "That constant exists from an earlier design note, but the active loss in the current training loop is adversarial plus class/cycle consistency."

## 8. Synthetic Generation Reality

This is the most important nuance.

The project is named SGAN/DSGAN and contains a full generator/discriminator/reconstructor training pipeline. However, `evaluate.generate_synthetic_images()` first tries `realistic_synthesis.generate_augmented_samples()`. The README explicitly says the visible synthetic path currently uses realistic augmentation from real training microscope fields because the existing GAN checkpoint produced mode-collapsed blurry samples.

So there are two generation concepts:

| Path | Code | Role |
|---|---|---|
| DSGAN generator | `Generator` in `models.py`, trained by `train_gan.py` | Research architecture and checkpoint-based generation fallback. |
| Realistic augmentation | `realistic_synthesis.py` | Reliable synthetic image path currently used for visible/demo training data. |

Interview-safe wording:

"The repo implements a conditional supervised GAN, but after visual sanity checks the pure GAN samples were not reliable enough. So the final visible data-generation path uses morphology-preserving augmentation as a fallback/production-safe augmentation method. I would present the GAN as the research experiment and the augmentation path as an engineering safeguard."

## 9. Realistic Synthesis Details

File: `src/sickle_cell_sgan/realistic_synthesis.py`

This module produces training-like images by augmenting real source images while preserving morphology.

Key steps:

| Function | What it does |
|---|---|
| `list_class_images()` | Finds class images in `data/low_data/train/<CLASS>`. |
| `_annotation_mask()` | Uses OpenCV connected components to detect dark annotation/bounding-box artifacts. |
| `_remove_annotation_lines()` | Inpaints detected annotation lines using `cv2.inpaint`. |
| `_source_style_score()` | Scores images to prefer clean microscope-style sources. |
| `_square_frame_crop()` | Crops image to a square frame. |
| `_normalize_stain()` | Adjusts color channels toward microscopy stain appearance. |
| `_apply_microscope_circle()` | Applies circular microscope-field masking with dark corners. |
| `_augment_image()` | Applies flips, small rotations, brightness/contrast/color changes, sharpening, blur, and noise. |
| `generate_augmented_samples()` | Repeats the above process and saves `synthetic_class{target}_idx{n}.png`. |

CV algorithms actually used:

1. Grayscale conversion.
2. Thresholding for dark annotation detection.
3. Connected components with statistics.
4. Morphological closing.
5. Contour detection and bounding rectangles.
6. Inpainting.
7. Canny edge detection in the validator.
8. Otsu thresholding and Hu moments in the validator.

No YOLO detector is used in this repository.

## 10. Classifier Pipeline

File: `src/sickle_cell_sgan/train_classifier.py`

The diagnosis model is ResNet18:

1. Load `torchvision.models.resnet18` with ImageNet weights.
2. Replace the final FC layer with `nn.Linear(..., 2)`.
3. Train with `CrossEntropyLoss`.
4. Use Adam optimizer with learning rate `0.0001` and weight decay `1e-5`.
5. Use cosine learning rate schedule.
6. Save best model by F1 score to `outputs/classifier_<suffix>.pth`.

Two classifier runs are intended:

| Model | Training data |
|---|---|
| `classifier_imbalanced.pth` | Real low-data train only. |
| `classifier_balanced.pth` | Real low-data train + synthetic sickle samples. |

Metrics computed:

1. Accuracy.
2. F1 score for sickle class.
3. Precision for sickle class.
4. Recall for sickle class.
5. Confusion matrix.
6. Classification report.

Interview phrase: "I focused on recall and F1, not only accuracy, because in medical screening a missed positive case is more harmful than a false alarm."

## 11. Inference Flow

Streamlit diagnosis flow:

```mermaid
flowchart TD
    A[User uploads image] --> B[PIL open and RGB conversion]
    B --> C[Resize to 128x128]
    C --> D[Normalize to mean 0.5 std 0.5]
    D --> E[Test-time augmentation]
    E --> F[ResNet18 classifier]
    F --> G[Softmax probabilities averaged over variants]
    G --> H[Predicted class and confidence]
    D --> I[Grad-CAM on layer4]
    I --> J[Heatmap overlay]
    H --> K[Streamlit display]
    J --> K
```

The app uses test-time augmentation in `predict_with_tta()`:

1. Original image.
2. Horizontal flip.
3. Vertical flip.
4. Rotate 90 degrees.
5. Rotate 270 degrees.

It averages class probabilities across these variants. That is reasonable for microscopy because orientation should not determine whether a cell is sickle or normal.

## 12. Grad-CAM Explanation

File: `src/sickle_cell_sgan/gradcam.py`

Grad-CAM is used for interpretability. It registers hooks on `layer4` of ResNet18:

1. Forward hook stores feature maps.
2. Backward hook stores gradients.
3. It backpropagates the target class score.
4. It averages gradients spatially to get channel weights.
5. It combines weighted activations into a heatmap.
6. It overlays the heatmap on the input image.

Interview phrase: "Grad-CAM helps show whether the classifier focuses on cell morphology regions instead of irrelevant background. It is not proof of clinical correctness, but it is useful sanity evidence."

## 13. Important Hyperparameters

| Name | Value | Meaning |
|---|---:|---|
| `IMAGE_SIZE` | 128 | Training/inference resolution for GAN and classifier. |
| `CHANNELS` | 3 | RGB microscopy images. |
| `NUM_CLASSES` | 2 | NORMAL and SICKLE_CELL. |
| `Z_DIM` | 256 | Latent channel dimension. |
| `Z_SPATIAL` | 4 | Spatial latent grid size. |
| `GEN_FEATURES` | 64 | Generator base feature width. |
| `DISC_FEATURES` | 64 | Discriminator base feature width. |
| `EPOCHS_GAN` | 50 | Current GAN training epochs in config. |
| `LR_GAN` | 0.0001 | GAN optimizer learning rate. |
| `BETA1`, `BETA2` | 0.5, 0.999 | Adam parameters common in GANs. |
| `LAMBDA_REG` | 5.0 | Reconstructor fake/cycle weight in `loss_F`. |
| `LAMBDA_CYC` | 2.0 | Generator cycle/class consistency weight. |
| `NUM_SYNTHETIC_SICKLE` | 80 | Intended added sickle images for balancing 40 to 120. |
| `EPOCHS_CLF` | 40 | Classifier epochs. |
| `CLF_LR` | 0.0001 | Classifier learning rate. |
| `BATCH_SIZE_GAN` | 4 | Small batch for VRAM. |
| `BATCH_SIZE_CLF` | 8 | Classifier batch size. |

## 14. Commands to Know

Actual pipeline command:

```powershell
py -3 scripts\run_pipeline.py --stage all
```

Individual stages:

```powershell
py -3 scripts\run_pipeline.py --stage prepare --data_root "G:\Sickle Cell Disease Dataset"
py -3 scripts\run_pipeline.py --stage train_gan
py -3 scripts\run_pipeline.py --stage generate
py -3 scripts\run_pipeline.py --stage train_clf
py -3 scripts\run_pipeline.py --stage evaluate
```

Run app:

```powershell
streamlit run app.py
```

Visual checks:

```powershell
py -3 scripts\sanity_check.py
py -3 scripts\edge_validator.py
```

Note: The README currently mentions `main.py`, but this repo does not contain a top-level `main.py`. The implemented CLI is `scripts/run_pipeline.py`.

## 15. Outputs and Evidence

| Output | Meaning |
|---|---|
| `outputs/generator_v2.pth` | Trained generator checkpoint. |
| `outputs/discriminator_v2.pth` | Trained discriminator checkpoint. |
| `outputs/reconstructor_v2.pth` | Trained reconstructor checkpoint. |
| `outputs/classifier_balanced.pth` | Best balanced classifier checkpoint. |
| `outputs/current_metrics.json` | Latest balanced model metrics used by app. |
| `outputs/gan_losses_v2.png` | GAN training loss curves. |
| `outputs/classifier_metrics.png` | Classifier metric curves. |
| `outputs/classifier_loss.png` | Classifier training loss. |
| `outputs/confusion_matrices.png` | Before/after confusion matrices. |
| `outputs/metrics_comparison.png` | Performance bar chart. |
| `outputs/edge_validation.png` | Edge/shape validation visualization. |

## 16. Strengths

1. The project addresses a real data imbalance problem in medical imaging.
2. It separates generation, classification, evaluation, visualization, and UI modules.
3. It uses class conditioning instead of unconditional generation.
4. It evaluates downstream diagnostic utility, not only sample appearance.
5. It prioritizes recall, which is clinically meaningful for disease screening.
6. It has interpretability through Grad-CAM.
7. It includes visual and structural sanity checks for generated images.
8. It is practical about GPU limits using small batches and gradient accumulation.
9. It has a Streamlit demo, making the research understandable to non-engineers.

## 17. Weaknesses and Honest Limitations

1. The pure GAN checkpoint had quality issues, and the visible synthetic path uses augmentation fallback.
2. The dataset is small and not enough for clinical-grade claims.
3. The test split is imbalanced and may contain source-distribution bias.
4. There is no external hospital validation dataset.
5. The README references missing/old files like `main.py` and `config_v2.py`.
6. No ONNX/TorchScript export exists in the current repo.
7. No unit tests are present for dataset preparation, metrics, or model loading.
8. The app is a research demo, not a medical device.
9. Some source positive images may include labelled/annotation artifacts, though the augmentation module tries to remove them.
10. `LAMBDA_L1` is defined but not used by the active GAN training loop.

## 18. Best Interview Answers

### Q: What is your project about?

It is a computer vision research prototype for sickle-cell microscopy diagnosis under low-data imbalance. I created a low-data training regime, generated class-specific synthetic/augmented sickle-cell images to balance the dataset, and trained a ResNet18 classifier to evaluate whether balancing improves sickle-cell detection, especially recall. The project also includes a Streamlit app with image upload, prediction confidence, Grad-CAM explainability, synthetic generation, and real-vs-synthetic comparison.

### Q: Why did you use a conditional GAN?

A normal GAN learns the overall image distribution but does not let me control which class it generates. A conditional GAN takes both noise and a class label, so I can specifically generate sickle-cell images for the minority class. That is important because the objective is class balancing, not just random image synthesis.

### Q: What is supervised about your SGAN?

The generator is conditioned on labels, and the discriminator has an auxiliary class prediction head. In addition, the reconstructor predicts the class from generated images, adding a semantic consistency constraint. So class labels supervise the generation process.

### Q: What is the role of the discriminator?

The discriminator has two jobs: distinguish real from fake images and predict the class label. It is multi-scale, so it judges both full-resolution cell details and downsampled global morphology. That helps the generator learn both texture and shape.

### Q: What is the reconstructor doing?

The reconstructor maps image to class label. Its purpose is to check that generated images actually contain the requested class identity. For example, if the generator is asked to create a sickle-cell image, the reconstructor should classify it as sickle. This discourages class-ambiguous samples.

### Q: Why use ResNet18 for diagnosis?

ResNet18 is a strong lightweight baseline. It has pretrained ImageNet features, is easy to fine-tune on small datasets, and is much cheaper than larger models. Since the dataset is small, a heavier model could overfit more easily.

### Q: Why is recall important here?

Recall measures how many actual sickle-cell cases the model catches. In medical screening, false negatives are dangerous because a patient with disease may be missed. So recall is more clinically important than accuracy alone.

### Q: What preprocessing do you use?

Images are converted to RGB, resized to `128 x 128`, converted to tensors, and normalized to mean `0.5` and standard deviation `0.5` per channel. Training data also gets light orientation-safe augmentation like horizontal flip and small rotation.

### Q: What CV algorithms are used?

The main classifier and GAN are deep learning based. Classical CV is used in the synthesis and validation utilities: thresholding, connected components, morphological closing, contour detection, inpainting, Canny edge detection, Otsu thresholding, Hu moments, and eccentricity estimation.

### Q: Did you use YOLO?

No. This repo does not use YOLO. The task is image-level classification and synthetic data generation, not object detection. If we later needed cell-level localization/counting, YOLO or a segmentation model could be added.

### Q: What is the biggest technical challenge?

GAN stability on a very small medical dataset. With few examples, GANs can mode-collapse or produce blurry samples. To handle that, I used class conditioning, multi-scale discrimination, minibatch standard deviation, label smoothing, gradient clipping, and a reconstructor. For the final demo data, the repo also uses a realistic augmentation path because it produced more reliable images.

### Q: How would you improve it?

I would add a larger external validation dataset, stronger augmentation baselines, segmentation or detection for cell-level analysis, FID/KID or domain-specific image quality metrics, ablation studies comparing real-only vs GAN vs augmentation, proper experiment tracking, unit tests, ONNX/TorchScript export, and clinical review of failure cases.

### Q: Is this production ready?

No. It is a research prototype. It shows a feasible pipeline and promising metrics, but production clinical deployment would require much larger data, external validation, calibration, robustness testing, regulatory review, privacy/security controls, and clinician-in-the-loop evaluation.

### Q: Explain the full pipeline end to end.

First, the original dataset is converted into a low-data split with NORMAL and SICKLE_CELL folders. Second, dataloaders resize and normalize images. Third, the GAN pipeline trains a generator, discriminator, and reconstructor using adversarial and class-consistency losses. Fourth, synthetic sickle-cell samples are generated; in the current reliable path, morphology-preserving augmentation creates those samples. Fifth, a baseline ResNet18 is trained on real imbalanced data, and a second ResNet18 is trained on real plus synthetic balanced data. Sixth, both are evaluated using accuracy, F1, precision, recall, and confusion matrices. Finally, the Streamlit app loads the balanced classifier for diagnosis and uses Grad-CAM for interpretability.

## 19. Principal Engineer Review

| Area | Score | Reason |
|---|---:|---|
| Architecture | 7/10 | Clear modular research pipeline, but docs and active entrypoints are slightly inconsistent. |
| Modularity | 8/10 | Good separation of config, data, models, training, evaluation, app. |
| Code quality | 7/10 | Readable and practical, though some stale constants/comments exist. |
| Dataset design | 6/10 | Good low-data simulation, but small data and no external validation. |
| Training pipeline | 7/10 | Includes stability tricks and staged CLI, but experiment tracking is minimal. |
| Inference pipeline | 7/10 | Clean Streamlit flow with TTA and Grad-CAM. |
| Evaluation | 6/10 | Standard classification metrics present, but lacks robust generative quality metrics and ablations. |
| Deployment readiness | 4/10 | Demo-ready, not productionized; no packaged API or export path. |
| Research quality | 7/10 | Good alignment with class-balanced medical synthesis, but GAN limitations must be clearly stated. |
| Production readiness | 3/10 | Needs clinical validation, robustness, monitoring, governance, and regulatory work. |

## 20. What To Memorize

Memorize this compact version:

"My project is Sickle Cell SGAN, a PyTorch and Streamlit research system for improving sickle-cell microscopy classification under class imbalance. I simulate a low-data setting, use a conditional supervised GAN-style architecture with a generator, multi-scale discriminator, and reconstructor, generate minority-class training images, and train a ResNet18 classifier before and after balancing. The important metric is sickle-cell recall because false negatives are clinically risky. The app supports upload-based diagnosis, confidence scores, Grad-CAM heatmaps, synthetic generation, and real-vs-synthetic comparison. The honest limitation is that the GAN struggled with sample quality, so the current reliable synthetic path uses morphology-preserving augmentation while the GAN remains the research architecture."

