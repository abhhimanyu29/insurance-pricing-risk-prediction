"""Local Streamlit demo for the trained medical-charge models."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ARTIFACTS = Path("artifacts")
st.set_page_config(page_title="Medical Cost Model Demo", page_icon="🩺")
st.title("Medical Cost Prediction Demo")
st.warning(
    "Educational demonstration only. A predicted historical medical charge "
    "is not an insurance premium, quote, or underwriting decision."
)
model_path = ARTIFACTS / "xgboost_challenger.joblib"
model_label = "XGBoost challenger"
if not model_path.exists():
    model_path = ARTIFACTS / "gamma_glm.joblib"
    model_label = "Gamma GLM benchmark"
if not model_path.exists():
    st.info("No trained model found. First run: "
            "`python src/train.py --data data/insurance.csv --output artifacts`")
    st.stop()
with st.form("prediction_form"):
    age = st.slider("Age", 18, 64, 35)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5)
    children = st.number_input("Children", min_value=0, max_value=10, value=0, step=1)
    sex = st.selectbox("Sex", ["female", "male"])
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    submitted = st.form_submit_button("Estimate medical charges")
if submitted:
    model = joblib.load(model_path)
    row = pd.DataFrame([{
        "age": age, "bmi": bmi, "children": children,
        "sex": sex, "smoker": smoker, "region": region,
    }])
    estimate = float(model.predict(row)[0])
    st.subheader(f"Estimated medical charges: {estimate:,.2f}")
    st.caption(f"Model: {model_label}. This is a model estimate, not a tariff or premium.")
