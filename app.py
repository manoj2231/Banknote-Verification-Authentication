import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Page Configuration
st.set_page_config(
    page_title="Banknote Authentication System",
    page_icon="💵",
    layout="wide"
)

# 2. Custom CSS for Dashboard Cards & Clean Aesthetics
st.markdown("""
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 25px 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.2rem;
    }
    .hero-banner p {
        margin: 8px 0 0 0;
        opacity: 0.85;
        font-size: 1.05rem;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
    .result-authentic {
        background-color: #d4edda;
        border-left: 6px solid #28a745;
        color: #155724;
        padding: 20px;
        border-radius: 8px;
        font-size: 1.2rem;
    }
    .result-fake {
        background-color: #f8d7da;
        border-left: 6px solid #dc3545;
        color: #721c24;
        padding: 20px;
        border-radius: 8px;
        font-size: 1.2rem;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Initialize Session State for Interactive Inputs
if "variance" not in st.session_state:
    st.session_state.variance = 3.6216
    st.session_state.skewness = 8.6661
    st.session_state.curtosis = -2.8073
    st.session_state.entropy = -0.4469

def load_authentic():
    st.session_state.variance = 3.6216
    st.session_state.skewness = 8.6661
    st.session_state.curtosis = -2.8073
    st.session_state.entropy = -0.4469

def load_counterfeit():
    st.session_state.variance = -1.3971
    st.session_state.skewness = 3.3191
    st.session_state.curtosis = -1.3927
    st.session_state.entropy = -1.9948

def reset_values():
    st.session_state.variance = 0.0
    st.session_state.skewness = 0.0
    st.session_state.curtosis = 0.0
    st.session_state.entropy = 0.0

# 4. Load Model (and Scaler if used)
@st.cache_resource
def load_assets():
    model = joblib.load("knn_model.pkl")
    # scaler = joblib.load("scaler.pkl")  # Uncomment if you used a scaler
    return model

model = load_assets()

# 5. Sidebar with Project Info & Interactive Preset Buttons
with st.sidebar:
    st.header("ℹ️ About the Model")
    st.write(
        "This app uses a **K-Nearest Neighbors (KNN)** classifier to detect "
        "whether a banknote is **Authentic** or **Counterfeit** using Wavelet "
        "Transformed image features."
    )
    st.divider()
    st.subheader("🧪 Quick Test Presets")
    st.write("Click a button below to auto-fill the input boxes:")
    
    st.button("✅ Load Authentic Sample", on_click=load_authentic, use_container_width=True)
    st.button("🚨 Load Counterfeit Sample", on_click=load_counterfeit, use_container_width=True)
    st.button("🔄 Reset to 0", on_click=reset_values, use_container_width=True)

# 6. Top Hero Header
st.markdown("""
    <div class="hero-banner">
        <h1>💵 Banknote Verification & Authentication</h1>
        <p>Enter the 4 Wavelet Transform image measurements below to verify banknote authenticity.</p>
    </div>
""", unsafe_allow_html=True)

# 7. Main Dashboard Layout
left_col, right_col = st.columns([1.2, 1], gap="large")

with left_col:
    st.subheader("📥 Wavelet Feature Inputs")
    
    c1, c2 = st.columns(2)
    with c1:
        variance = st.number_input(
            "Variance of Wavelet",
            key="variance",
            format="%.4f",
            help="Measures pixel intensity variation across the banknote image."
        )
        curtosis = st.number_input(
            "Curtosis of Wavelet",
            key="curtosis",
            format="%.4f",
            help="Measures the sharpness/peakedness of the image intensity distribution."
        )
        
    with c2:
        skewness = st.number_input(
            "Skewness of Wavelet",
            key="skewness",
            format="%.4f",
            help="Measures asymmetry in the wavelet transformed image data."
        )
        entropy = st.number_input(
            "Entropy of Image",
            key="entropy",
            format="%.4f",
            help="Measures randomness or texture complexity in the banknote image."
        )

    predict_btn = st.button("🔍 Verify Banknote", type="primary", use_container_width=True)

with right_col:
    st.subheader("📊 Input Profile & Result")
    
    # Live visual bar chart of the entered values
    chart_df = pd.DataFrame({
        "Feature": ["Variance", "Skewness", "Curtosis", "Entropy"],
        "Value": [variance, skewness, curtosis, entropy]
    }).set_index("Feature")
    st.bar_chart(chart_df, height=210, color="#11998e")

    # Prediction Output Box
    if predict_btn:
        input_data = np.array([[variance, skewness, curtosis, entropy]])
        
        # If you used a scaler during training, uncomment the line below:
        # input_data = scaler.transform(input_data)
        
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        confidence = np.max(proba) * 100

        # Note: Standard UCI Banknote dataset uses 0 = Authentic, 1 = Counterfeit
        # (Change == 0 to == 1 if your notebook encoded 1 as Authentic)
        if prediction == 0:
            st.markdown(f"""
                <div class="result-authentic">
                    <strong>✅ AUTHENTIC BANKNOTE</strong><br>
                    Model Confidence: <strong>{confidence:.1f}%</strong>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-fake">
                    <strong>🚨 COUNTERFEIT (FAKE) BANKNOTE</strong><br>
                    Model Confidence: <strong>{confidence:.1f}%</strong>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.info("👈 Adjust the 4 feature values or use a sidebar preset, then click **Verify Banknote**.")
