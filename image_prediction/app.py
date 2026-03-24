"""
app.py — Streamlit Frontend for Image-Based Car Price Prediction
=================================================================
A production-ready Streamlit UI that lets users:
1. Upload a car image
2. Enter car features (year, KMs, fuel, transmission, owner)
3. Get AI-powered condition assessment + price prediction

Flow:
  User Upload → CNN Condition Detection → Feature Engineering → RF Price Prediction
"""

import os
import sys
import streamlit as st
import numpy as np
from PIL import Image

# ─── Ensure project root is in path ─────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    APP_TITLE, APP_SUBTITLE, APP_ICON,
    FUEL_TYPES, TRANSMISSIONS, OWNERS, CURRENCY_SYMBOL,
    EVAL_DIR, CNN_MODEL_PATH, PRICE_MODEL_PATH
)
from utils.predictor import CarPricePredictor
from utils.image_processor import ImageProcessor


# ─── Page Configuration ─────────────────────────────────────────
st.set_page_config(
    page_title="AI Car Price Predictor",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ─── Custom CSS for Premium Dark UI ─────────────────────────────
st.markdown("""
<style>
    /* ── Global Dark Theme ─────────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e2e8f0;
    }
    
    /* ── Main container ────────────────────────────────────── */
    .main .block-container {
        max-width: 1100px;
        padding: 2rem 1rem;
    }
    
    /* ── Glassmorphism Cards ────────────────────────────────── */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    
    /* ── Header Styling ────────────────────────────────────── */
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .main-header h1 {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 1.05rem;
    }
    
    /* ── Price Display ─────────────────────────────────────── */
    .price-display {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(168,85,247,0.15));
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 16px;
        margin: 1rem 0;
    }
    .price-display .price {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #22c55e, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .price-display .subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 0.3rem;
    }
    
    /* ── Condition Badge ───────────────────────────────────── */
    .condition-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 99px;
        font-weight: 700;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .condition-good {
        background: rgba(34,197,94,0.15);
        color: #22c55e;
        border: 1px solid rgba(34,197,94,0.3);
    }
    .condition-average {
        background: rgba(234,179,8,0.15);
        color: #eab308;
        border: 1px solid rgba(234,179,8,0.3);
    }
    .condition-bad {
        background: rgba(239,68,68,0.15);
        color: #ef4444;
        border: 1px solid rgba(239,68,68,0.3);
    }
    
    /* ── Metric Cards ──────────────────────────────────────── */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card .value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #a78bfa;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
    
    /* ── Confidence Bar ────────────────────────────────────── */
    .confidence-container {
        background: rgba(255,255,255,0.05);
        border-radius: 99px;
        height: 12px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 99px;
        background: linear-gradient(90deg, #6366f1, #a855f7, #22c55e);
        transition: width 1s ease;
    }
    
    /* ── Sidebar ───────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: rgba(15, 15, 30, 0.95);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    
    /* ── Expander styling ──────────────────────────────────── */
    .streamlit-expanderHeader {
        font-weight: 600;
        color: #a78bfa;
    }
    
    /* ── Divider ───────────────────────────────────────────── */
    .styled-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(99,102,241,0.4), transparent);
        margin: 1.5rem 0;
        border: none;
    }
    
    /* ── Tech badges ───────────────────────────────────────── */
    .tech-badges {
        display: flex;
        gap: 0.5rem;
        justify-content: center;
        flex-wrap: wrap;
        margin: 1rem 0;
    }
    .tech-badge {
        background: rgba(99,102,241,0.12);
        border: 1px solid rgba(99,102,241,0.2);
        color: #a78bfa;
        padding: 0.3rem 0.8rem;
        border-radius: 99px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    
    /* ── Footer ────────────────────────────────────────────── */
    .footer {
        text-align: center;
        padding: 2rem 0;
        color: #475569;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255,255,255,0.05);
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Initialize Predictor (cached) ──────────────────────────────
@st.cache_resource
def load_predictor():
    """
    Load and cache the prediction pipeline.
    Uses st.cache_resource to load models only once across sessions.
    """
    predictor = CarPricePredictor()
    success = predictor.load_models()
    return predictor, success


# ─── Header Section ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🚗 AI Car Price Predictor</h1>
    <p>Upload a car image + enter features → Get instant AI-powered price prediction</p>
    <div class="tech-badges">
        <span class="tech-badge">🧠 MobileNetV2 CNN</span>
        <span class="tech-badge">🌲 Random Forest</span>
        <span class="tech-badge">📸 Image Analysis</span>
        <span class="tech-badge">⚡ Real-time</span>
        <span class="tech-badge">🇮🇳 Indian Market</span>
    </div>
</div>
<div class="styled-divider"></div>
""", unsafe_allow_html=True)


# ─── Load Models ────────────────────────────────────────────────
predictor, models_loaded = load_predictor()

if not models_loaded:
    st.error("""
    ⚠️ **Models not loaded!** Please train the models first:
    ```bash
    cd image_prediction
    python data/generate_car_data.py
    python data/generate_damage_data.py   
    python models/train_price_model.py
    python models/train_cnn.py  # Optional, requires TensorFlow
    ```
    """)


# ─── Main Layout: Two Columns ───────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")


# ─── LEFT COLUMN: Image Upload ──────────────────────────────────
with col_left:
    st.markdown("### 📸 Upload Car Image")
    
    # ─── File uploader ───────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload a clear photo of the car",
        type=["jpg", "jpeg", "png", "webp"],
        help="For best results, upload a clear exterior photo showing the car's body condition.",
        key="car_image_upload"
    )
    
    if uploaded_file:
        # ─── Display uploaded image ──────────────────────────
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Car Image", use_container_width=True)
        
        # ─── Show image stats ────────────────────────────────
        features = ImageProcessor.extract_image_features(image)
        
        st.markdown("**Image Analysis:**")
        img_cols = st.columns(3)
        img_cols[0].metric("Brightness", f"{features['brightness']:.2f}")
        img_cols[1].metric("Color Variance", f"{features['color_variance']:.2f}")
        img_cols[2].metric("Edge Density", f"{features['edge_density']:.3f}")
    else:
        # ─── Placeholder when no image ───────────────────────
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 3rem 1rem;">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">📷</div>
            <p style="color: #94a3b8;">
                Drag and drop a car image here<br>
                <small>Supported: JPG, PNG, WebP</small>
            </p>
        </div>
        """, unsafe_allow_html=True)


# ─── RIGHT COLUMN: Car Features ─────────────────────────────────
with col_right:
    st.markdown("### 🚘 Car Details")
    
    # ─── Year input ──────────────────────────────────────────
    year = st.slider(
        "📅 Year of Manufacture",
        min_value=2005, max_value=2025, value=2019,
        help="Manufacturing year of the car"
    )
    
    # ─── KMs Driven ──────────────────────────────────────────
    kms_driven = st.number_input(
        "🛣️ Kilometers Driven",
        min_value=500, max_value=500000, value=45000, step=1000,
        help="Total kilometers driven"
    )
    
    # ─── Feature selectors in two columns ────────────────────
    feat_col1, feat_col2 = st.columns(2)
    
    with feat_col1:
        fuel_type = st.selectbox(
            "⛽ Fuel Type",
            FUEL_TYPES,
            index=0,
            help="Type of fuel the car uses"
        )
        
        owner = st.selectbox(
            "👤 Owner Type",
            OWNERS,
            index=0,
            help="Number of previous owners"
        )
    
    with feat_col2:
        transmission = st.selectbox(
            "⚙️ Transmission",
            TRANSMISSIONS,
            index=0,
            help="Manual or Automatic transmission"
        )
    
    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
    
    # ─── Predict Button ──────────────────────────────────────
    predict_clicked = st.button(
        "🔮 Predict Price",
        use_container_width=True,
        type="primary",
        disabled=(not models_loaded or uploaded_file is None)
    )
    
    if not uploaded_file:
        st.info("📸 Please upload a car image to enable prediction")


# ─── Prediction Logic ───────────────────────────────────────────
if predict_clicked and uploaded_file and models_loaded:
    
    with st.spinner("🔍 Analyzing car condition and predicting price..."):
        try:
            # ─── Reset file pointer ──────────────────────────────
            uploaded_file.seek(0)
            image = Image.open(uploaded_file)
            
            # ─── Run prediction pipeline ─────────────────────────
            result = predictor.predict(
                image=image,
                year=year,
                kms_driven=kms_driven,
                fuel_type=fuel_type,
                transmission=transmission,
                owner=owner
            )
            
            # ─── Display Results ─────────────────────────────────
            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
            st.markdown("## 🎯 Prediction Results")
            
            # ─── Price Display ───────────────────────────────────
            price = result["price"]["price"]
            price_lakhs = result["price"]["price_lakhs"]
            confidence = result["confidence"]
            condition = result["condition"]
            
            st.markdown(f"""
            <div class="price-display">
                <div class="price">{CURRENCY_SYMBOL}{price:,.0f}</div>
                <div class="subtitle">
                    Estimated Selling Price &nbsp;|&nbsp; 
                    {CURRENCY_SYMBOL}{price_lakhs:.2f} Lakhs
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # ─── Confidence Bar ──────────────────────────────────
            st.markdown(f"""
            <div style="margin: 0.5rem 0;">
                <div style="display: flex; justify-content: space-between; font-size: 0.85rem;">
                    <span style="color: #94a3b8;">Confidence</span>
                    <span style="color: #a78bfa; font-weight: 700;">{confidence}%</span>
                </div>
                <div class="confidence-container">
                    <div class="confidence-fill" style="width: {confidence}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # ─── Condition Assessment ────────────────────────────
            cond = condition["condition"]
            cond_css = f"condition-{cond}"
            cond_label = cond.upper()
            cond_score = condition["score"]
            cond_method = condition["method"].upper()
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.5rem;">
                        Car Condition
                    </div>
                    <span class="condition-badge {cond_css}">{cond_label}</span>
                    <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;">
                        Score: {cond_score} | Method: {cond_method}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with res_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.3rem;">
                        Price Model
                    </div>
                    <div class="value" style="font-size: 1.1rem;">Random Forest</div>
                    <div class="label">
                        R2: {result['model_info'].get('rf_r2', 'N/A')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with res_col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.3rem;">
                        CNN Method
                    </div>
                    <div class="value" style="font-size: 1.1rem;">{cond_method}</div>
                    <div class="label">
                        {'MobileNetV2' if cond_method == 'CNN' else 'Image Heuristic'}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # ─── Condition Probabilities ─────────────────────────
            st.markdown("#### 📊 Condition Probabilities")
            probs = condition["probabilities"]
            prob_cols = st.columns(3)
            for i, (label, pct) in enumerate(probs.items()):
                colors = {"good": "#22c55e", "average": "#eab308", "bad": "#ef4444"}
                prob_cols[i].markdown(f"""
                <div style="text-align: center;">
                    <div style="font-weight: 700; color: {colors.get(label, '#a78bfa')}; 
                         text-transform: uppercase; font-size: 0.8rem;">{label}</div>
                    <div style="font-size: 1.3rem; font-weight: 700;">{pct}%</div>
                </div>
                """, unsafe_allow_html=True)
                prob_cols[i].progress(pct / 100)
            
            # ─── Input Summary ───────────────────────────────────
            with st.expander("📋 Input Summary", expanded=False):
                summary_cols = st.columns(3)
                summary_cols[0].write(f"**Year:** {year}")
                summary_cols[0].write(f"**KMs:** {kms_driven:,}")
                summary_cols[1].write(f"**Fuel:** {fuel_type}")
                summary_cols[1].write(f"**Transmission:** {transmission}")
                summary_cols[2].write(f"**Owner:** {owner}")
                summary_cols[2].write(f"**Condition:** {cond_label} ({cond_score})")
        
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
            st.exception(e)


# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    This system uses **two AI models** working together:
    
    1. **CNN (MobileNetV2)** analyzes the uploaded car image 
       to detect condition (Good/Average/Bad)
    
    2. **Random Forest** combines the condition score with
       car features to predict the selling price
    """)
    
    st.markdown("---")
    
    # ─── Model Status ────────────────────────────────────────
    st.markdown("### 🔧 Model Status")
    info = predictor.get_model_info()
    
    if info["cnn_available"]:
        st.success("✅ CNN Model: Loaded")
    else:
        st.warning("⚠️ CNN Model: Using Heuristic")
    
    if info["price_model_available"]:
        st.success("✅ Price Model: Loaded")
    else:
        st.error("❌ Price Model: Not Found")
    
    if info["metadata"]:
        r2 = info["metadata"].get("rf_r2")
        mae = info["metadata"].get("rf_mae")
        if r2:
            st.metric("R² Score", f"{r2:.4f}")
        if mae:
            st.metric("MAE", f"₹{mae:,.0f}")
    
    st.markdown("---")
    
    # ─── Visualizations ──────────────────────────────────────
    st.markdown("### 📊 Model Performance")
    
    viz_options = {
        "Predicted vs Actual": "predicted_vs_actual.png",
        "Feature Importance": "feature_importance.png",
        "Price Distribution": "price_distribution.png",
        "Price vs Year": "price_vs_year.png",
        "Price vs Condition": "price_vs_condition.png",
        "Correlation Heatmap": "correlation_heatmap.png",
        "Residual Distribution": "residual_distribution.png",
        "Fuel Type Analysis": "price_by_fuel.png",
        "Metrics Summary": "metrics_summary.png",
    }
    
    selected_viz = st.selectbox("Select Visualization", list(viz_options.keys()))
    plot_path = os.path.join(EVAL_DIR, viz_options[selected_viz])
    
    if os.path.exists(plot_path):
        st.image(plot_path, caption=selected_viz, use_container_width=True)
    else:
        st.info("Plot not available. Train the model first.")
    
    # ─── CNN Training History ────────────────────────────────
    cnn_plot = os.path.join(EVAL_DIR, "cnn_training_history.png")
    if os.path.exists(cnn_plot):
        st.markdown("### 🧠 CNN Training")
        st.image(cnn_plot, caption="CNN Training History", use_container_width=True)


# ─── Footer ─────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>🚗 <strong>Image-Based Car Price Prediction</strong></p>
    <p>Built with Streamlit • MobileNetV2 • Random Forest • Python</p>
</div>
""", unsafe_allow_html=True)
