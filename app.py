import streamlit as st
import numpy as np
import joblib

# 1. Page Configuration
st.set_page_config(page_title="Stone Column Capacity Predictor", page_icon="🏗️", layout="centered")

# 2. Load the trained model and scaler
# (Streamlit's @st.cache_resource keeps the model loaded in memory for speed)
@st.cache_resource
def load_ai_model():
    model = joblib.load('svr_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

svr_model, scaler = load_ai_model()

# 3. App Header and Description
st.title("🏗️ Single Stone Column Bearing Capacity Predictor")
st.markdown("""
Welcome to the AI-powered predictive tool for estimating the ultimate bearing capacity ($q_{ult}$) of single stone columns. 
This tool utilizes a highly accurate Support Vector Regression (SVR) model derived from our published research.

**Instructions:** Adjust the geotechnical parameters below using the sliders, and click 'Predict' to estimate the capacity.
""")

st.divider()

# 4. User Input Section (Sliders)
st.subheader("Input Geotechnical Parameters")

# Creating columns for a cleaner layout
col1, col2, col3 = st.columns(3)

with col1:
    Cu = st.number_input("Undrained Shear Strength, Cu (kPa)", min_value=1.0, max_value=150.0, value=30.0, step=1.0)
with col2:
    Phi = st.number_input("Friction Angle, Φ (°)", min_value=30.0, max_value=55.0, value=40.0, step=0.5)
with col3:
    Ar = st.number_input("Area Replacement Ratio, Ar", min_value=0.01, max_value=1.50, value=0.60, step=0.05)

st.divider()

# 5. Prediction Logic
if st.button("Predict Ultimate Bearing Capacity", type="primary"):
    
    # Format the inputs exactly how the AI expects them (a 2D numpy array)
    input_data = np.array([[Cu, Phi, Ar]])
    
    # Scale the inputs using the saved StandardScaler
    input_scaled = scaler.transform(input_data)
    
    # Make the prediction
    prediction = svr_model.predict(input_scaled)
    
    # Display the Result
    st.success("### Prediction Complete!")
    st.metric(label="Estimated Ultimate Bearing Capacity ($q_{ult}$)", value=f"{prediction[0]:.2f} kPa")
    
    st.info("Note: This prediction is based on the SVR algorithm trained on specific dataset boundaries. Please ensure your inputs fall within typical ranges for accurate estimations.")

# 6. Footer / Reference
st.markdown("---")
st.caption("Developed as part of the research: *Prediction of Ultimate Bearing Capacity of Single Stone Column Using Machine Learning Tools*")