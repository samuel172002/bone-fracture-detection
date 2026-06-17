import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import streamlit as st
from PIL import Image
from torchvision import transforms

from model import get_model
from gradcam import generate_gradcam

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_PATH   = os.path.join(ROOT, "saved_models", "best_model.pth")
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

PREPROCESS = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.CenterCrop(280),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FractureAI — Bone Fracture Detection",
    layout="wide",
    page_icon="🦴",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d1117 0%, #0f1923 60%, #0d1117 100%);
    color: #e6edf3;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1f2d 0%, #0a1628 100%);
    border-right: 1px solid #1e3a5f;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0e2a45 0%, #1a3a5c 40%, #0e2a45 100%);
    border: 1px solid #1e6091;
    border-radius: 16px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -40%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(30,96,145,0.25) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #79c0ff, #a5d6ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
}
.hero p {
    color: #8b949e;
    font-size: 1.05rem;
    margin: 0;
    max-width: 600px;
}
.hero-badges {
    display: flex;
    gap: 0.6rem;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.badge {
    background: rgba(88,166,255,0.12);
    border: 1px solid rgba(88,166,255,0.3);
    color: #58a6ff;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}

/* ── Cards ── */
.card {
    background: #0d1f2d;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.card-title {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #58a6ff;
    margin-bottom: 0.6rem;
}

/* ── Result banners ── */
.result-fracture {
    background: linear-gradient(135deg, #3d0f0f 0%, #5a1a1a 100%);
    border: 1px solid #f85149;
    border-left: 5px solid #f85149;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.result-safe {
    background: linear-gradient(135deg, #0d2b1d 0%, #1a3d28 100%);
    border: 1px solid #3fb950;
    border-left: 5px solid #3fb950;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.result-icon { font-size: 2.5rem; line-height: 1; }
.result-label {
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.1;
}
.result-fracture .result-label { color: #f85149; }
.result-safe    .result-label { color: #3fb950; }
.result-sub { font-size: 0.85rem; color: #8b949e; margin-top: 0.2rem; }

/* ── Confidence meter ── */
.conf-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin: 0.8rem 0;
}
.conf-bar-bg {
    flex: 1;
    height: 10px;
    background: #161b22;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #21262d;
}
.conf-bar-fill-frac {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #f85149, #ff7b72);
    transition: width 0.4s ease;
}
.conf-bar-fill-safe {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #3fb950, #56d364);
    transition: width 0.4s ease;
}
.conf-pct {
    font-size: 1.1rem;
    font-weight: 700;
    min-width: 52px;
    text-align: right;
    color: #e6edf3;
}

/* ── Stat chips ── */
.stat-row { display: flex; gap: 0.8rem; margin: 1rem 0; flex-wrap: wrap; }
.stat-chip {
    background: #0d1f2d;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    text-align: center;
    flex: 1;
    min-width: 100px;
}
.stat-chip .val {
    font-size: 1.3rem;
    font-weight: 800;
    color: #58a6ff;
    display: block;
}
.stat-chip .lbl {
    font-size: 0.72rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Image panels ── */
.panel-label {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #58a6ff;
    margin-bottom: 0.4rem;
}

/* ── Section header ── */
.section-hdr {
    font-size: 1rem;
    font-weight: 700;
    color: #8b949e;
    border-bottom: 1px solid #21262d;
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem 0;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    font-size: 0.78rem;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: #0d1f2d !important;
    border: 2px dashed #1e3a5f !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #58a6ff !important;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.8rem 1.1rem;
    font-size: 0.8rem;
    color: #8b949e;
    margin-top: 1.5rem;
}

/* ── Sidebar extras ── */
.sidebar-metric {
    background: rgba(88,166,255,0.08);
    border: 1px solid rgba(88,166,255,0.2);
    border-radius: 8px;
    padding: 0.7rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.85rem;
}
.sidebar-metric span { color: #58a6ff; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🧠 Loading AI model...")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = get_model(freeze_backbone=False)
    if not os.path.exists(CKPT_PATH):
        st.error("❌ Model checkpoint not found. Run `python src/train.py` first.")
        st.stop()
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, device


def preprocess_image(pil_img: Image.Image):
    rgb     = pil_img.convert("RGB")
    resized = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.CenterCrop(280),
    ])(rgb)
    orig_np      = np.array(resized, dtype=np.float32) / 255.0
    image_tensor = PREPROCESS(rgb).unsqueeze(0)
    return image_tensor, orig_np


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🦴 FractureAI")
    st.markdown("<hr style='border-color:#1e3a5f;margin:0.5rem 0 1rem'>", unsafe_allow_html=True)

    st.markdown("**⚙️ Detection Settings**")
    threshold = st.slider(
        "Sensitivity threshold",
        min_value=0.10, max_value=0.90,
        value=0.30, step=0.05,
        help="Lower = catches more fractures (higher sensitivity). 0.30 is the Youden-optimal point.",
    )

    # Live threshold interpretation
    if threshold <= 0.25:
        mode_text, mode_color = "High Sensitivity", "#f0883e"
    elif threshold <= 0.40:
        mode_text, mode_color = "Balanced", "#3fb950"
    else:
        mode_text, mode_color = "High Specificity", "#58a6ff"
    st.markdown(
        f"<div style='text-align:center;padding:0.4rem;border-radius:8px;"
        f"background:rgba(88,166,255,0.08);border:1px solid rgba(88,166,255,0.2);"
        f"color:{mode_color};font-weight:700;font-size:0.85rem;margin-top:-0.3rem'>"
        f"Mode: {mode_text}</div>", unsafe_allow_html=True
    )

    st.markdown("<hr style='border-color:#1e3a5f;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("**📊 Model Stats**")
    st.markdown("""
<div class='sidebar-metric'>Accuracy <span>86%</span></div>
<div class='sidebar-metric'>AUC-ROC <span>0.806</span></div>
<div class='sidebar-metric'>Architecture <span>EfficientNet-B3</span></div>
<div class='sidebar-metric'>Training images <span>4,083</span></div>
""", unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e3a5f;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("**🔬 How it works**")
    st.markdown(
        "<div style='font-size:0.82rem;color:#8b949e;line-height:1.6'>"
        "The model uses <b style='color:#c9d1d9'>EfficientNet-B3</b> fine-tuned on FracAtlas (~4k X-rays). "
        "<b style='color:#c9d1d9'>Grad-CAM</b> backpropagates gradients through the last convolutional "
        "block to highlight the bone regions driving the prediction."
        "</div>", unsafe_allow_html=True
    )

    st.markdown("<hr style='border-color:#1e3a5f;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.72rem;color:#484f58;text-align:center'>"
        "Dataset: <a href='https://www.kaggle.com/datasets/bmadushanirodrigo/fracatlas-dataset' "
        "style='color:#58a6ff'>FracAtlas</a> · License CC-BY-NC-SA-4.0"
        "</div>", unsafe_allow_html=True
    )


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🦴 FractureAI</h1>
  <p>AI-powered musculoskeletal X-ray analysis with explainable Grad-CAM heatmaps.<br>
     Upload an X-ray and get an instant fracture assessment.</p>
  <div class="hero-badges">
    <span class="badge">⚡ GPU Accelerated</span>
    <span class="badge">🔬 EfficientNet-B3</span>
    <span class="badge">🗺️ Grad-CAM XAI</span>
    <span class="badge">🏥 FracAtlas Dataset</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Sample images ─────────────────────────────────────────────────────────────
sample_files = []
if os.path.isdir(SAMPLES_DIR):
    sample_files = [f for f in os.listdir(SAMPLES_DIR)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]

selected_sample = None
if sample_files:
    st.markdown("<div class='section-hdr'>🖼️ Sample X-rays — click to analyse</div>",
                unsafe_allow_html=True)
    cols = st.columns(min(len(sample_files), 4))
    for i, fname in enumerate(sample_files[:4]):
        with cols[i]:
            thumb = Image.open(os.path.join(SAMPLES_DIR, fname)).convert("RGB")
            st.image(thumb, use_container_width=True)
            if st.button(f"Analyse →", key=f"sample_{i}", use_container_width=True):
                selected_sample = os.path.join(SAMPLES_DIR, fname)

    st.markdown("<hr style='border-color:#21262d;margin:1.2rem 0'>", unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-hdr'>📤 Upload your X-ray</div>", unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Drag & drop or click to browse — JPG / PNG",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

# Resolve active image
active_image: Image.Image | None = None
if uploaded is not None:
    active_image = Image.open(uploaded)
elif selected_sample is not None:
    active_image = Image.open(selected_sample)


# ── Inference & results ───────────────────────────────────────────────────────
if active_image is not None:
    model, device = load_model()
    image_tensor, orig_np = preprocess_image(active_image)
    image_tensor = image_tensor.to(device)

    with st.spinner("🧠 Running AI analysis & generating Grad-CAM..."):
        overlay, prob, label = generate_gradcam(model, image_tensor, orig_np, threshold=threshold)

    # Image panels
    st.markdown("<div class='section-hdr'>📷 Analysis Results</div>", unsafe_allow_html=True)
    col_orig, col_cam = st.columns(2)
    with col_orig:
        st.markdown("<div class='panel-label'>📷 Original X-ray</div>", unsafe_allow_html=True)
        st.image(active_image.convert("RGB"), use_container_width=True)
    with col_cam:
        st.markdown("<div class='panel-label'>🌡️ Grad-CAM Attention Map</div>", unsafe_allow_html=True)
        st.image(overlay, use_container_width=True)
        st.markdown(
            "<div style='font-size:0.75rem;color:#484f58;margin-top:0.3rem'>"
            "🔴 High attention &nbsp;|&nbsp; 🔵 Low attention</div>",
            unsafe_allow_html=True
        )

    # Result banner
    confidence_pct = prob * 100 if label == "Fractured" else (1 - prob) * 100
    bar_class      = "conf-bar-fill-frac" if label == "Fractured" else "conf-bar-fill-safe"

    if label == "Fractured":
        st.markdown(f"""
<div class="result-fracture">
  <div class="result-icon">⚠️</div>
  <div>
    <div class="result-label">Fracture Detected</div>
    <div class="result-sub">The model identified patterns consistent with a bone fracture.</div>
  </div>
</div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div class="result-safe">
  <div class="result-icon">✅</div>
  <div>
    <div class="result-label">No Fracture Detected</div>
    <div class="result-sub">The model found no strong indicators of a fracture.</div>
  </div>
</div>""", unsafe_allow_html=True)

    # Confidence bar
    st.markdown(f"""
<div class="conf-row">
  <div style="font-size:0.85rem;color:#8b949e;min-width:100px">Confidence</div>
  <div class="conf-bar-bg">
    <div class="{bar_class}" style="width:{confidence_pct:.1f}%"></div>
  </div>
  <div class="conf-pct">{confidence_pct:.1f}%</div>
</div>""", unsafe_allow_html=True)

    # Stat chips
    raw_prob_pct = prob * 100
    st.markdown(f"""
<div class="stat-row">
  <div class="stat-chip"><span class="val">{raw_prob_pct:.1f}%</span><span class="lbl">Fracture probability</span></div>
  <div class="stat-chip"><span class="val">{threshold:.2f}</span><span class="lbl">Threshold used</span></div>
  <div class="stat-chip"><span class="val">{'GPU ⚡' if torch.cuda.is_available() else 'CPU'}</span><span class="lbl">Compute</span></div>
</div>""", unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
<div class="disclaimer">
  ⚠️ <strong>Medical Disclaimer:</strong> FractureAI is an assistive tool for educational purposes only.
  It is <strong>not a substitute</strong> for professional medical diagnosis.
  Always consult a qualified radiologist or physician for clinical decisions.
</div>""", unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
<div style="text-align:center;padding:3rem 2rem;background:#0d1f2d;border:2px dashed #1e3a5f;
            border-radius:16px;margin-top:1rem">
  <div style="font-size:4rem;margin-bottom:1rem">🩻</div>
  <div style="font-size:1.2rem;font-weight:700;color:#58a6ff;margin-bottom:0.5rem">
    Ready to analyse your X-ray
  </div>
  <div style="color:#8b949e;font-size:0.9rem">
    Upload a musculoskeletal X-ray above or select a sample image to get started.<br>
    Supported formats: JPG, PNG
  </div>
</div>
""", unsafe_allow_html=True)
