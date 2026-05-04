# Sickle Cell SGAN

Research project for sickle-cell microscopy synthesis, class balancing, and
diagnosis experiments.

## Quick Start

```powershell
py -3 -m pip install -r requirements.txt
py -3 main.py --stage generate
py -3 main.py --stage train_clf
streamlit run app.py
```

To rebuild the low-data split from the original dataset:

```powershell
py -3 main.py --stage all --data_root "G:\Sickle Cell Disease Dataset"
```

## Project Layout

```text
sickle-cell-sgan/
├── app/                         # Streamlit UI implementation
│   └── streamlit_app.py
├── assets/                      # Static UI/report assets
│   └── images/
├── data/                        # Local datasets and generated synthetic data
│   ├── low_data/
│   └── synthetic/
├── docs/                        # Reports and documentation
│   └── PROJECT_REPORT.md
├── outputs/                     # Model checkpoints, plots, generated samples
├── scripts/                     # CLI entry points and utility scripts
│   ├── run_pipeline.py
│   ├── sanity_check.py
│   ├── edge_validator.py
│   └── experimental/
├── src/
│   └── sickle_cell_sgan/        # Main Python package
│       ├── config_v2.py
│       ├── data_utils.py
│       ├── models.py
│       ├── train_gan_v2.py
│       ├── train_classifier.py
│       ├── evaluate.py
│       ├── realistic_synthesis.py
│       ├── visualize.py
│       └── gradcam.py
├── tools/                       # Non-runtime helper material
├── app.py                       # Compatibility wrapper for Streamlit
├── main.py                      # Compatibility wrapper for pipeline
├── config.py                    # Compatibility wrapper
├── config_v2.py                 # Compatibility wrapper
├── requirements.txt
└── README.md
```

## Common Commands

Generate synthetic training images:

```powershell
py -3 main.py --stage generate
```

Train classifiers:

```powershell
py -3 main.py --stage train_clf
```

Run the full pipeline:

```powershell
py -3 main.py --stage all
```

Run Streamlit:

```powershell
streamlit run app.py
```

## Notes

The visible synthetic-image path currently uses realistic augmentation from
training microscope fields because the existing GAN checkpoint produced
mode-collapsed blurry samples. Treat those outputs as augmentation-based
synthetic data, not pure GAN samples.
