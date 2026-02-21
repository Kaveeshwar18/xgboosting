import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Diabetes AI", page_icon="🧬", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #667eea, #764ba2);
}
.title {
    font-size: 50px;
    font-weight: bold;
    text-align: center;
    color: white;
}
.card {
    padding: 25px;
    border-radius: 15px;
    background: white;
    box-shadow: 0 8px 20px rgba(0,0,0,0.2);
}
.stButton>button {
    background: linear-gradient(90deg, #ff416c, #ff4b2b);
    color: white;
    font-size: 20px;
    border-radius: 12px;
    padding: 10px 30px;
}
.success-box {
    padding: 20px;
    background: linear-gradient(90deg, #00b09b, #96c93d);
    color: white;
    border-radius: 12px;
    text-align: center;
    font-size: 22px;
}
.danger-box {
    padding: 20px;
    background: linear-gradient(90deg, #ff416c, #ff4b2b);
    color: white;
    border-radius: 12px;
    text-align: center;
    font-size: 22px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("xgboost_diabetes_model.pkl")

model = load_model()

st.markdown('<div class="title">🧬 Diabetes Prediction System</div>', unsafe_allow_html=True)
st.markdown("---")

st.markdown('<div class="card">', unsafe_allow_html=True)

# Automatically detect required features
n_features = model.n_features_in_

st.write(f"🔎 Model expects **{n_features} features**")

inputs = []

cols = st.columns(2)

for i in range(n_features):
    with cols[i % 2]:
        value = st.number_input(f"Feature {i+1}", value=0.0)
        inputs.append(value)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICT ----------------
if st.button("🚀 Predict Now"):
    input_data = np.array([inputs])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.markdown('<div class="danger-box">⚠️ High Risk of Diabetes</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="success-box">✅ Low Risk of Diabetes</div>',
                    unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 👨‍💻 Developed by Kaveeshwar | XGBoost ML App")