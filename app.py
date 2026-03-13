import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load model and encoder
# -----------------------------
import pickle
# -----------------------------
# Load model and encoder
# -----------------------------
import os

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, "bankruptcy_model.pkl")
encoder_path = os.path.join(BASE_DIR, "encoder.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(encoder_path, "rb") as f:
    encoder = pickle.load(f)
# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Bankruptcy Prediction",
    page_icon="🏢",
    layout="wide"
)

# -----------------------------
# Header
# -----------------------------
st.title("🏢 Bankruptcy Prediction System")
st.markdown("### Machine Learning Model for Company Risk Analysis")

st.image(
    "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40",
    use_container_width=True
)

st.write("---")

# -----------------------------
# Input Section
# -----------------------------
st.subheader("Enter Company Risk Factors")

col1, col2 = st.columns(2)

with col1:
    industrial_risk = st.select_slider("Industrial Risk", options=[0,0.5,1])
    management_risk = st.select_slider("Management Risk", options=[0,0.5,1])
    financial_flexibility = st.select_slider("Financial Flexibility", options=[0,0.5,1])

with col2:
    credibility = st.select_slider("Credibility", options=[0,0.5,1])
    competitiveness = st.select_slider("Competitiveness", options=[0,0.5,1])
    operating_risk = st.select_slider("Operating Risk", options=[0,0.5,1])

st.write("---")

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Bankruptcy Risk"):

    input_data = np.array([[industrial_risk,
                            management_risk,
                            financial_flexibility,
                            credibility,
                            competitiveness,
                            operating_risk]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    result = encoder.inverse_transform(prediction)

    st.subheader("Prediction Result")

    if result[0] == "bankruptcy":
        st.error("⚠️ High Risk: Company likely to go BANKRUPT")
        st.progress(float(probability[0][0]))
    else:
        st.success("✅ Low Risk: Company NOT likely to go bankrupt")
        st.progress(float(probability[0][1]))

    st.write(f"Prediction Confidence: **{max(probability[0])*100:.2f}%**")

st.write("---")

# -----------------------------
# Footer
# -----------------------------
st.markdown(
"""
### 📊 Model Information
- Model Used: **Random Forest Classifier**
- Features Used: 6 Risk Indicators
"""
)