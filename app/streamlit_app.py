import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import json
import base64
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
import glob

# Ensure project package is importable when running Streamlit directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sickle_cell_sgan import config
from sickle_cell_sgan.models import Generator, Reconstructor
from sickle_cell_sgan.gradcam import GradCAM
from sickle_cell_sgan.data_utils import get_transforms
from sickle_cell_sgan.realistic_synthesis import generate_augmented_samples

# Set page config
st.set_page_config(
    page_title="CGAN | Sickle Cell Research",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CACHE RESOURCES ---
@st.cache_resource
def load_classifier():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, config.NUM_CLASSES)
    clf_path = os.path.join(config.OUTPUT_DIR, 'classifier_balanced.pth')
    model.has_trained_weights = False
    if os.path.exists(clf_path):
        model.load_state_dict(torch.load(clf_path, map_location=config.DEVICE))
        model.has_trained_weights = True
    return model.to(config.DEVICE).eval()

@st.cache_resource
def load_generator():
    G = Generator(config.Z_DIM, config.NUM_CLASSES, config.CHANNELS, config.GEN_FEATURES).to(config.DEVICE)
    gen_path = os.path.join(config.OUTPUT_DIR, 'generator_v2.pth')
    if os.path.exists(gen_path):
        G.load_state_dict(torch.load(gen_path, map_location=config.DEVICE))
    return G.eval()


@st.cache_data
def load_current_metrics():
    metrics_path = PROJECT_ROOT / 'outputs' / 'current_metrics.json'
    if not metrics_path.exists():
        return {}
    with metrics_path.open('r', encoding='utf-8') as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def predict_with_tta(model, image):
    """Average predictions over orientation-safe microscopy transforms."""
    transform = get_transforms(config.IMAGE_SIZE)
    variants = [
        image,
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        image.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        image.transpose(Image.Transpose.ROTATE_90),
        image.transpose(Image.Transpose.ROTATE_270),
    ]

    tensors = torch.stack([transform(img) for img in variants]).to(config.DEVICE)
    with torch.no_grad():
        outputs = model(tensors)
        probs = torch.softmax(outputs, dim=1).mean(dim=0)
    pred_class = torch.argmax(probs).item()
    return probs, pred_class, probs[pred_class].item()

# --- CUSTOM STYLING ---
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Outfit:wght@300;400;600&family=Space+Mono&display=swap');
    
    :root {{
        --bg-dark: #0a0a0a;
        --accent-red: #d63031;
        --accent-green: #00b894;
        --text-main: #f5f5f5;
        --text-dim: #a0a0a0;
        --glass: rgba(255, 255, 255, 0.03);
        --border-color: rgba(255, 255, 255, 0.1);
    }}

    .stApp {{
        background-color: var(--bg-dark);
        color: var(--text-main);
        font-family: 'Outfit', sans-serif;
    }}

    header {{visibility: hidden;}}
    .main .block-container {{padding-top: 1rem;}}

    .hero-section {{
        position: relative;
        padding: 3rem 2rem;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 2rem;
        background: linear-gradient(135deg, rgba(214, 48, 49, 0.1) 0%, rgba(10, 10, 10, 0.8) 50%);
    }}

    .hero-title {{
        font-family: 'Syne', sans-serif;
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 0.5rem;
        background: linear-gradient(to right, #fff, #d63031);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -2px;
    }}

    .status-badge {{
        background: rgba(214, 48, 49, 0.2);
        border: 1px solid var(--accent-red);
        color: var(--accent-red);
        padding: 4px 12px;
        border-radius: 4px;
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        display: inline-block;
        margin-bottom: 1rem;
    }}

    .report-card {{
        background: var(--glass);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border-color);
        padding: 2rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }}

    .section-label {{
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: var(--accent-red);
        text-transform: uppercase;
        margin-bottom: 1rem;
        display: block;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 2rem;
        background-color: transparent;
        border-bottom: 1px solid var(--border-color);
    }}

    .stTabs [data-baseweb="tab"] {{
        height: 50px;
        background-color: transparent !important;
        border: none !important;
        color: var(--text-dim) !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.9rem !important;
    }}

    .stTabs [aria-selected="true"] {{
        color: var(--accent-red) !important;
        border-bottom: 2px solid var(--accent-red) !important;
    }}

    .objective-heading {{
        color: var(--accent-red);
        font-weight: 700;
        text-transform: uppercase;
        font-family: 'Space Mono', monospace;
        font-size: 0.9rem;
        letter-spacing: 1px;
        display: block;
        margin-bottom: 0.2rem;
    }}

    .objective-text {{
        color: var(--text-dim);
        font-size: 0.95rem;
        line-height: 1.5;
        margin-bottom: 1.2rem;
        display: block;
    }}

    .prediction-box {{
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid var(--border-color);
        text-align: center;
        margin-top: 1rem;
    }}

    .insight-layer {{
        background: linear-gradient(180deg, rgba(214, 48, 49, 0.05) 0%, rgba(10, 10, 10, 0) 100%);
        border-left: 2px solid var(--accent-red);
        padding: 1.5rem;
        margin-top: 2rem;
    }}

    .insight-title {{
        font-family: 'Syne', sans-serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 0.5rem;
    }}

    .prediction-label {{
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
    }}
</style>
""", unsafe_allow_html=True)

# --- HERO ---
st.markdown('<div class="hero-section">', unsafe_allow_html=True)
hcol1, hcol2 = st.columns([2, 1])
with hcol1:
    st.markdown('<div class="status-badge">RESEARCH PLATFORM ACTIVE</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">SICKLE CELL CGAN</div>', unsafe_allow_html=True)
    st.markdown('<p style="color: #a0a0a0; font-family: \'Space Mono\';">INTELLIGENT MORPHOLOGY SYNTHESIS & DIAGNOSIS</p>', unsafe_allow_html=True)
with hcol2:
    hero_path = PROJECT_ROOT / 'assets' / 'images' / 'hero_image.png'
    if hero_path.exists():
        st.image(str(hero_path), width=300)
st.markdown('</div>', unsafe_allow_html=True)

# --- MAIN NAVIGATION (TABS) ---
tab_home, tab_diag, tab_gen, tab_comp = st.tabs([
    "📊 SUMMARY", 
    "🔬 DIAGNOSIS", 
    "🎨 GENERATION", 
    "🔍 COMPARISON"
])

# ===================== TAB: SUMMARY =====================
with tab_home:
    current_metrics = load_current_metrics()
    card_image_width = 640
    wide_image_width = 1100
    grid_image_width = 240

    def format_metric_value(value):
        if isinstance(value, (int, float)):
            return f"{value:.2%}"
        return "N/A"

    if current_metrics:
        metrics_summary = (
            f"Accuracy: <b>{format_metric_value(current_metrics.get('accuracy'))}</b> "
            f"| F1: <b>{format_metric_value(current_metrics.get('f1'))}</b> "
            f"| Precision: <b>{format_metric_value(current_metrics.get('precision'))}</b> "
            f"| Recall: <b>{format_metric_value(current_metrics.get('recall'))}</b>"
        )
    else:
        metrics_summary = "Run evaluation to populate the latest accuracy, F1-score, precision, and recall."

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown('<span class="section-label">01 // PROJECT OVERVIEW</span>', unsafe_allow_html=True)
        st.subheader("Our Research Objectives")
        st.markdown(f"""
        <span class="objective-heading">Solve Data Scarcity</span>
        <span class="objective-text">Sickle Cell images are extremely rare. We use CGAN to "create" high-quality synthetic images that mimic real cell morphology.</span>
        
        <span class="objective-heading">Fix AI Bias</span>
        <span class="objective-text">Standard AI often misses Sickle cells because they are outnumbered 3:1. We balance the training data to a perfect 1:1 ratio.</span>
        
        <span class="objective-heading">Smart Diagnosis</span>
        <span class="objective-text">Doctors don't just get a "Yes/No". Our system provides a <b>Heatmap (Grad-CAM)</b> showing exactly which part of the cell is diseased.</span>
        
        <span class="objective-heading">Current Metrics</span>
        <span class="objective-text">{metrics_summary}</span>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("The Sickle Cell Crisis")
        st.markdown("""
        - **300,000+** infants born annually with SCD.
        - **Neglected**: Less than 5 public image datasets exist for deep learning globally.
        - **Morphology is Key**: The "Crescent" shape is the diagnostic signature we preserve.
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        # Beyond the Human Eye Section
        st.markdown("""
        <div class="insight-layer">
            <div class="insight-title">Beyond the Human Eye</div>
            <p style="font-size: 0.95rem; color: var(--text-dim); line-height: 1.6;">
                The challenge of Sickle Cell diagnosis lies in the <b>hidden morphology</b>. At standard magnification, 
                cells often appear like normal discs, masking the underlying disease. Only through high-resolution 
                microscopy and diagrammatic analysis can the true "crescent" signature be confirmed.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Grid for the 3 images
        v_col1, v_col2, v_col3 = st.columns(3)
        with v_col1:
            img_path = PROJECT_ROOT / 'assets' / 'images' / 'visuals' / 'smear_overview.jpg'
            if img_path.exists():
                st.image(str(img_path), caption="Standard Blood Smear", use_container_width=True)
        with v_col2:
            img_path = PROJECT_ROOT / 'assets' / 'images' / 'visuals' / 'sickle_diagram.png'
            if img_path.exists():
                st.image(str(img_path), caption="Morphology Diagram", use_container_width=True)
        with v_col3:
            img_path = PROJECT_ROOT / 'assets' / 'images' / 'visuals' / 'micro_zoom.jpg'
            if img_path.exists():
                st.image(str(img_path), caption="High-Res Microscopic Zoom", use_container_width=True)

        st.markdown("""
        <p style="font-size: 0.85rem; color: #666; font-style: italic; text-align: center; margin-top: 10px;">
            Our CGAN is trained on these precise morphological details, allowing it to "see" and "synthesize" 
            signatures that are often ambiguous or invisible to the naked eye.
        </p>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown('<span class="section-label">02 // CURRENT METRICS</span>', unsafe_allow_html=True)
        if current_metrics:
            metric_cols = st.columns(4)
            metric_items = [
                ("ACCURACY", "accuracy"),
                ("F1-SCORE", "f1"),
                ("PRECISION", "precision"),
                ("RECALL", "recall"),
            ]
            for col, (label, key) in zip(metric_cols, metric_items):
                with col:
                    st.markdown(
                        f"<div style='border-top: 1px solid #333; padding-top:5px;'>"
                        f"<small>{label}</small><br>"
                        f"<b>{format_metric_value(current_metrics.get(key))}</b>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            updated_at = current_metrics.get("updated_at")
            if updated_at:
                st.caption(f"Last updated: {updated_at}")

            metrics_chart_path = PROJECT_ROOT / 'outputs' / 'classifier_metrics.png'
            if metrics_chart_path.exists():
                st.image(
                    str(metrics_chart_path),
                    caption="Current model metrics across epochs",
                    width=card_image_width,
                )
        else:
            st.info("Current metrics not found. Run evaluation to generate outputs/current_metrics.json.")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown('<span class="section-label">02 // TRAINING LOSS</span>', unsafe_allow_html=True)
        loss_chart_path = PROJECT_ROOT / 'outputs' / 'classifier_loss.png'
        if loss_chart_path.exists():
            st.image(
                str(loss_chart_path),
                caption="Classifier training loss",
                width=card_image_width,
            )
        else:
            st.info("Classifier training loss plot not found. Run --stage train_clf to generate outputs/classifier_loss.png.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">03 // GAN EVIDENCE</span>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#a0a0a0;'>G takes noise + class label → synthetic cell. "
        "D takes an image → predicts real vs fake (+ class). "
        "Loss curves show the adversarial tug-of-war. "
        "Visual samples show G’s improvement and realism.</p>",
        unsafe_allow_html=True,
    )

    gan_loss_path = PROJECT_ROOT / 'outputs' / 'gan_losses_v2.png'
    if not gan_loss_path.exists():
        gan_loss_path = PROJECT_ROOT / 'outputs' / 'gan_losses.png'
    if gan_loss_path.exists():
        st.image(
            str(gan_loss_path),
            caption="Generator loss and Discriminator loss co-evolve; D learns to spot fakes, G learns to fool D.",
            width=wide_image_width,
        )
    else:
        st.info("GAN loss plot not found in outputs/.")

    sample_paths = sorted(glob.glob(str(PROJECT_ROOT / 'outputs' / 'sample_epoch*.png')))
    if not sample_paths:
        preview_dirs = glob.glob(str(PROJECT_ROOT / 'outputs' / 'preview_*'))
        preview_paths = []
        for pdir in preview_dirs:
            preview_paths += glob.glob(os.path.join(pdir, "*.png"))
            preview_paths += glob.glob(os.path.join(pdir, "*.jpg"))
        sample_paths = sorted(preview_paths)

    if sample_paths:
        st.markdown("**Generator output progression**", unsafe_allow_html=True)
        key_samples = [sample_paths[0]]
        if len(sample_paths) > 2:
            key_samples.append(sample_paths[len(sample_paths) // 2])
        if len(sample_paths) > 1:
            key_samples.append(sample_paths[-1])
        for path in key_samples:
            st.image(path, width=wide_image_width)
        st.caption("G improves texture/morphology across epochs.")
    else:
        st.info("Sample progression images not found (outputs/sample_epoch*.png).")

    real_vs_syn_path = PROJECT_ROOT / 'outputs' / 'real_vs_synthetic.png'
    if real_vs_syn_path.exists():
        st.image(
            str(real_vs_syn_path),
            caption="Real vs synthetic: what D tries to distinguish and what G tries to match.",
            width=wide_image_width,
        )
    else:
        sample_dir = PROJECT_ROOT / 'outputs' / 'samples'
        if sample_dir.exists():
            sample_imgs = sorted(
                glob.glob(str(sample_dir / "*.png")) + glob.glob(str(sample_dir / "*.jpg"))
            )
            if sample_imgs:
                st.markdown("**Real vs synthetic samples**", unsafe_allow_html=True)
                sample_cols = st.columns(3)
                for idx, path in enumerate(sample_imgs[:6]):
                    with sample_cols[idx % 3]:
                        st.image(path, width=grid_image_width)
            else:
                st.info("Real vs synthetic samples not found in outputs/samples/.")
        else:
            st.info("Real vs synthetic image not found in outputs/.")
    st.markdown('</div>', unsafe_allow_html=True)

    # --- ARCHITECTURE SECTION ---
    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">03 // ARCHITECTURAL INNOVATIONS</span>', unsafe_allow_html=True)
    arch_col1, arch_col2, arch_col3 = st.columns(3)

    with arch_col1:
        st.markdown("### 🧬 CGAN Generator")
        st.markdown("""
        <div class="arch-tag">4×4 SPATIAL NOISE</div>
        <div class="arch-tag">FULLY CONVOLUTIONAL</div>
        <div class="arch-tag">CLASS EMBEDDING</div>
        <p style="font-size: 0.9rem; color: #a0a0a0;">
        Translation-invariant textures achieved through spatial noise injection and local conditioning.
        </p>
        """, unsafe_allow_html=True)

    with arch_col2:
        st.markdown("### 🔍 Multi-Scale Discriminator")
        st.markdown("""
        <div class="arch-tag">SHAPE (128×128)</div>
        <div class="arch-tag">TEXTURE (64×64)</div>
        <div class="arch-tag">MODE CONTROL</div>
        <p style="font-size: 0.9rem; color: #a0a0a0;">
        Dual-scale evaluation prevents mode collapse by focusing on both global morphology and local cell smear context.
        </p>
        """, unsafe_allow_html=True)

    with arch_col3:
        st.markdown("### 🔄 CGAN Reconstructor")
        st.markdown("""
        <div class="arch-tag">CYCLE LOSS</div>
        <div class="arch-tag">Eq. 6 ADAPTATION</div>
        <div class="arch-tag">MORPHOLOGY PRESERVATION</div>
        <p style="font-size: 0.9rem; color: #a0a0a0;">
        Enforces identity preservation (L_y) through a reconstruction path, ensuring synthetic cells stay true to their label.
        </p>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== TAB: DIAGNOSIS =====================
with tab_diag:
    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">03 // AUTOMATED DIAGNOSIS</span>', unsafe_allow_html=True)
    st.subheader("Upload Smear for Analysis")
    
    uploaded_file = st.file_uploader("Choose a microscopy image...", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file:
        classifier = load_classifier()
        if not getattr(classifier, 'has_trained_weights', False):
            st.error("Trained classifier not found: outputs/classifier_balanced.pth")
            st.stop()

        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
        transform = get_transforms(config.IMAGE_SIZE)
        input_tensor = transform(image).unsqueeze(0).to(config.DEVICE)
        probs, pred_class, conf = predict_with_tta(classifier, image)
            
        with col2:
            label = config.CLASS_NAMES[pred_class]
            color = "#d63031" if pred_class == 1 else "#00b894"
            st.markdown(f"""
            <div class="prediction-box" style="border-color: {color}; background: {color}10;">
                <div style="color: {color}; font-size: 0.8rem; font-family: 'Space Mono';">PREDICTION</div>
                <div class="prediction-label" style="color: {color};">{label}</div>
                <div style="font-size: 1.2rem; margin-top: 0.5rem;">Confidence: {conf:.1%}</div>
            </div>
            """, unsafe_allow_html=True)
            
            if conf < 0.65:
                st.warning("Low-confidence result. Use this as a research demo output, not a clinical decision.")

            for i, name in enumerate(config.CLASS_NAMES):
                st.progress(probs[i].item(), text=f"{name}")

        with col3:
            try:
                gradcam = GradCAM(classifier, target_layer='layer4')
                _, cam_img, _ = gradcam.generate(input_tensor)
                gradcam.remove_hooks()
                st.image(cam_img, caption="Grad-CAM Heatmap (Morphology Focus)", use_container_width=True)
            except:
                st.warning("Grad-CAM visualization unavailable for this image.")
    else:
        st.info("Please upload a blood smear image to perform diagnostic analysis.")
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== TAB: GENERATION =====================
with tab_gen:
    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">04 // SYNTHETIC SYNTHESIS</span>', unsafe_allow_html=True)
    st.subheader("Generate Training-Like Synthetic Cells")
    
    gcol1, gcol2 = st.columns([1, 3])
    with gcol1:
        selected_class = st.selectbox("Target Class:", config.CLASS_NAMES)
        class_idx = config.CLASS_NAMES.index(selected_class)
        num_samples = st.slider("Samples to generate:", 4, 8, 6)
        output_size = st.selectbox("Output Resolution:", [256, 512], index=0)
        seed = st.number_input("Random Seed:", 0, 999, 42)
        
        if st.button("🎨 GENERATE", type="primary"):
            try:
                images = generate_augmented_samples(
                    num_samples,
                    class_idx,
                    output_size=output_size,
                    seed=int(seed),
                    output_dir=config.SYNTHETIC_DIR,
                    save=True,
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
                st.stop()
            st.session_state['gen_imgs'] = images
            st.session_state['gen_cls'] = selected_class
            st.session_state['gen_res'] = output_size

    with gcol2:
        if 'gen_imgs' in st.session_state:
            imgs = st.session_state['gen_imgs']
            cls_name = st.session_state['gen_cls']
            res = st.session_state.get('gen_res', config.SYNTHETIC_IMAGE_SIZE)
            grid_cols = st.columns(4)
            for i, img in enumerate(imgs):
                with grid_cols[i % 4]:
                    st.image(img, caption=f"Synthetic {cls_name} ({res}x{res})", use_container_width=True)
        else:
            st.info("Select a class and click generate to create high-resolution training-like cells.")
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== TAB: COMPARISON =====================
with tab_comp:
    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">05 // MORPHOLOGY VERIFICATION</span>', unsafe_allow_html=True)
    st.subheader("Real vs Synthetic Verification")
    
    ctype = st.radio("Select Class to Compare:", ["NORMAL", "SICKLE_CELL"], horizontal=True)
    
    ccol1, ccol2 = st.columns(2)
    
    real_path = os.path.join(config.LOW_DATA_DIR, 'train', ctype)
    syn_dir = config.SYNTHETIC_DIR
    
    with ccol1:
        st.markdown("**REAL SAMPLES** (From Dataset)")
        if os.path.exists(real_path):
            files = glob.glob(os.path.join(real_path, "*.png")) + glob.glob(os.path.join(real_path, "*.jpg"))
            if files:
                st.image(files[:4], width=140)
            else: st.warning("Dataset samples not found in current directory.")
        else: st.warning(f"Real image path missing: {real_path}")
        
    with ccol2:
        st.markdown("**SYNTHETIC SAMPLES** (Training-like augmentation)")
        c_idx = 0 if ctype == "NORMAL" else 1
        if os.path.exists(syn_dir):
            # FIX: Filenames are synthetic_class0_idx*.png
            syn_files = glob.glob(os.path.join(syn_dir, f"synthetic_class{c_idx}_*.png"))
            if syn_files:
                st.image(syn_files[:4], width=140)
            else: 
                st.error("No synthetic images found. Please run 'Stage: Generate' in the main pipeline to populate this folder.")
        else: st.warning(f"Synthetic directory missing: {syn_dir}")
        
    st.markdown('</div>', unsafe_allow_html=True)

# Footer removed as requested
