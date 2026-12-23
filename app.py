import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ========== Page Configuration ==========
st.set_page_config(
    page_title="UCS Prediction App",
    page_icon="🧱",
    layout="wide"
)

# ========== Load Model & Conformal Artifacts ==========
@st.cache_resource
def load_artifacts():
    model, feature_names, conformal_residuals = None, None, None
    try:
        model = joblib.load('ucs_model.pkl')
        feature_names = joblib.load('feature_names.pkl')
    except FileNotFoundError:
        st.error("❌ Model files ('ucs_model.pkl' or 'feature_names.pkl') not found!")
        return None, None, None

    try:
        conformal_residuals = np.asarray(joblib.load('conformal_residuals.pkl'), dtype=float)
    except FileNotFoundError:
        conformal_residuals = None

    return model, feature_names, conformal_residuals

model, feature_names, conformal_residuals = load_artifacts()

# ========== Custom CSS for Geotechnical Theme ==========
st.markdown("""
    <style>
        /* Main background */
        .stApp {
            background-color: #f5f0e8;
        }
        
        /* All text color fix */
        .stApp, .stMarkdown, .stText, .stNumberInput label, .stSelectbox label, .stTextInput label, .stSlider label {
            color: #2d1f14 !important;
        }
        
        /* Title styling */
        .main-title {
            color: #3d2b1f !important;
            font-size: 42px;
            font-weight: bold;
            text-align: center;
            padding: 10px 0;
            border-bottom: 4px solid #8b6b4c;
            margin-bottom: 10px;
        }
        
        /* Subtitle styling */
        .sub-title {
            color: #5c3d2e !important;
            font-size: 18px;
            text-align: center;
            margin-bottom: 20px;
        }
        
        /* Input section header */
        .section-header {
            background-color: #d4c5b2;
            padding: 12px 20px;
            border-radius: 8px;
            color: #2d1f14 !important;
            font-weight: bold;
            font-size: 20px;
            border-left: 6px solid #8b6b4c;
            margin-bottom: 20px;
        }
        
        /* Prediction box */
        .prediction-box {
            background: linear-gradient(145deg, #d4c5b2, #c4b5a2);
            border: 3px solid #8b6b4c;
            border-radius: 15px;
            padding: 28px;
            text-align: center;
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
            margin: 15px 0;
        }
        
        .prediction-value {
            color: #2d1f14 !important;
            font-size: 46px;
            font-weight: bold;
        }
        
        .prediction-label {
            color: #3d2b1f !important;
            font-size: 19px;
            font-weight: 600;
        }

        .interval-subtext {
            color: #4d3a2a !important;
            font-size: 17px;
            margin-top: 8px;
            font-weight: 500;
        }
        
        /* Button styling */
        .stButton > button {
            background-color: #8b6b4c;
            color: white !important;
            font-weight: bold;
            font-size: 18px;
            border-radius: 10px;
            padding: 10px 40px;
            border: none;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            background-color: #6b4c3b;
            transform: scale(1.02);
        }
        
        /* Input fields */
        .stNumberInput > div > div > input {
            background-color: #faf7f2;
            border: 2px solid #c4b5a2;
            border-radius: 6px;
            color: #2d1f14 !important;
        }
        
        .stNumberInput label {
            color: #2d1f14 !important;
            font-weight: 500;
        }
        
        /* Expander header */
        .streamlit-expanderHeader {
            background-color: #d4c5b2;
            border-radius: 8px;
            color: #2d1f14 !important;
            font-weight: 600;
        }
        
        /* Expander content */
        .streamlit-expanderContent {
            background-color: #faf7f2;
            border-radius: 0 0 8px 8px;
        }
        
        /* Metric box */
        [data-testid="metric-container"] {
            background-color: #e8ddd0;
            border-radius: 12px;
            padding: 15px;
            border: 2px solid #8b6b4c;
        }
        
        /* Dataframe text */
        .dataframe {
            color: #2d1f14 !important;
        }
        
        /* Warning and info boxes */
        .stAlert {
            color: #2d1f14 !important;
        }
        
        /* Caption text */
        .stCaption {
            color: #4d3a2a !important;
        }
    </style>
""", unsafe_allow_html=True)

# ========== Helper Function for Conformal Quantile ==========
def compute_conformal_q(residuals: np.ndarray, confidence_level: float) -> float:
    """Split Conformal Prediction finite-sample quantile q_hat."""
    alpha = 1.0 - confidence_level
    n = len(residuals)
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(max(level, 0.0), 1.0)
    return float(np.quantile(residuals, level, method="higher"))

# ========== Title Section ==========
st.markdown('<div class="main-title">🏗️ UCS Prediction App</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Geotechnical Engineering - Unconfined Compressive Strength Prediction with Conformal Uncertainty</div>', unsafe_allow_html=True)

# ========== About Section ==========
with st.expander("ℹ️ About This App"):
    st.markdown("""
    This application uses a **Gradient Boosting** machine learning model to predict the 
    **Unconfined Compressive Strength (UCS)** of stabilized clayey soil based on **18 input parameters**, 
    paired with **Split Conformal Prediction** intervals for uncertainty quantification.
    
    **Model Highlights:**
    - Trained on 18 geotechnical and mix-design input features
    - Predicts point UCS in **kPa** (kilopascals)
    - Provides distribution-free **Conformal Prediction intervals** calibrated on the held-out validation set
    
    **How to use:**
    1. Enter all **18** soil and additive parameters below
    2. Select the desired conformal confidence level (e.g., 90% or 95%)
    3. Click **"Predict UCS"** to view the point estimate and uncertainty interval
    """)

# ========== Conformal Prediction Settings ==========
st.markdown('<div class="section-header">📐 Conformal Prediction Settings</div>', unsafe_allow_html=True)
cp_col1, cp_col2 = st.columns([1, 2])
with cp_col1:
    confidence_level = st.selectbox(
        "Target Coverage (Confidence Level)",
        options=[0.80, 0.85, 0.90, 0.95],
        index=2,  # Default: 90%
        format_func=lambda x: f"{int(x * 100)}%"
    )
with cp_col2:
    if conformal_residuals is not None:
        q_hat_preview = compute_conformal_q(conformal_residuals, confidence_level)
        st.info(
            f"✅ Conformal calibration loaded (`n_cal = {len(conformal_residuals)}`). "
            f"Half-width quantile: **±{q_hat_preview:.2f} kPa** at {int(confidence_level*100)}% target coverage."
        )
    else:
        st.warning(
            "⚠️ File `'conformal_residuals.pkl'` not found. "
            "Run the calibration export script to enable conformal prediction intervals."
        )

# ========== Input Section ==========
st.markdown('<div class="section-header">📊 Enter 18 Soil Parameters</div>', unsafe_allow_html=True)

if feature_names:
    if len(feature_names) != 18:
        st.warning(f"⚠️ Expected 18 features, but 'feature_names.pkl' contains {len(feature_names)} features.")

    # Split input fields into two columns for better layout (9 per column)
    col1, col2 = st.columns(2)
    input_values = []
    mid_point = (len(feature_names) + 1) // 2

    for i, feature in enumerate(feature_names):
        target_col = col1 if i < mid_point else col2
        with target_col:
            value = st.number_input(
                f"{feature}",
                value=0.0,
                format="%.4f",
                key=f"input_{i}",
                help=f"Enter value for {feature}"
            )
            input_values.append(value)

    # ========== Prediction Button ==========
    st.markdown("---")
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        predict_button = st.button("🔮 Predict UCS", type="primary", use_container_width=True)

    # ========== Prediction Logic ==========
    if predict_button:
        if model is not None:
            try:
                input_df = pd.DataFrame([input_values], columns=feature_names)
                prediction = float(model.predict(input_df)[0])

                # Compute Conformal Prediction Interval if residuals are available
                tau = 4000.0
                if conformal_residuals is not None:
                    q_hat = compute_conformal_q(conformal_residuals, confidence_level)
                    lower_bound = max(0.0, prediction - q_hat)
                    upper_bound = prediction + q_hat
                    interval_width = upper_bound - lower_bound
                else:
                    q_hat = lower_bound = upper_bound = interval_width = None

                # ========== Display Results ==========
                st.markdown("---")
                st.markdown('<div class="section-header">✅ Prediction Result</div>', unsafe_allow_html=True)

                if lower_bound is not None:
                    interval_html = (
                        f'<div class="interval-subtext">'
                        f'{int(confidence_level*100)}% Conformal Prediction Interval: '
                        f'<strong>[{lower_bound:.2f}, {upper_bound:.2f}] kPa</strong>'
                        f'</div>'
                    )
                else:
                    interval_html = '<div class="interval-subtext">Conformal interval unavailable (missing calibration file)</div>'

                st.markdown(f"""
                    <div class="prediction-box">
                        <div class="prediction-label">Predicted Unconfined Compressive Strength (UCS)</div>
                        <div class="prediction-value">{prediction:.2f} kPa</div>
                        {interval_html}
                    </div>
                """, unsafe_allow_html=True)

                # Metrics row
                if lower_bound is not None:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Lower Bound", f"{lower_bound:.2f} kPa")
                    m2.metric("Point Prediction", f"{prediction:.2f} kPa")
                    m3.metric("Upper Bound", f"{upper_bound:.2f} kPa")
                    m4.metric("Interval Width", f"{interval_width:.2f} kPa")

                # Threshold indicator (tau = 4000 kPa)
                if prediction >= tau:
                    st.warning(
                        f"⚠️ High-strength regime: predicted UCS exceeds τ = {tau:.0f} kPa. "
                        "Use the conformal interval carefully and consider laboratory verification."
                    )
                else:
                    st.success(f"ℹ️ Predicted UCS is within the standard range (≤ {tau:.0f} kPa).")

                # Visual progress bar (scaled to 10000 kPa for high-strength stabilized soils)
                st.progress(min(max(prediction / 10000.0, 0.0), 1.0))
                st.caption(f"📊 Relative UCS scale (0–10,000 kPa): {prediction:.2f} kPa")

                # ========== Show & Export Input + Result Data ==========
                with st.expander("📋 View Input Data & Export Report"):
                    st.dataframe(input_df, use_container_width=True)

                    export_df = input_df.copy()
                    export_df["Predicted_UCS_kPa"] = round(prediction, 2)
                    if lower_bound is not None:
                        export_df[f"CP_Lower_{int(confidence_level*100)}%_kPa"] = round(lower_bound, 2)
                        export_df[f"CP_Upper_{int(confidence_level*100)}%_kPa"] = round(upper_bound, 2)
                        export_df["CP_Width_kPa"] = round(interval_width, 2)

                    csv = export_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Prediction Report (CSV)",
                        data=csv,
                        file_name="ucs_conformal_prediction.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"❌ Prediction Error: {str(e)}")
                st.info("Please make sure all 18 values are entered correctly.")
        else:
            st.error("❌ Model not loaded. Please check the model files.")
else:
    st.warning("⚠️ Feature names not found. Please check the 'feature_names.pkl' file.")

# ========== Footer ==========
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #4d3a2a; padding: 10px; font-size: 14px;">
        📌 Developed for Geotechnical Engineering Research | Gradient Boosting + Conformal Prediction
    </div>
""", unsafe_allow_html=True)
