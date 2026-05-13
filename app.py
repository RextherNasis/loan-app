import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction App")
st.write("Enter applicant details to predict whether the loan will be approved or rejected.")

# =========================
# LOAD MODEL AND ENCODERS
# =========================
BASE_DIR = Path(__file__).parent

try:
    model = pickle.load(open(BASE_DIR / "loan_model.pkl", "rb"))
    encoders = pickle.load(open(BASE_DIR / "encoders.pkl", "rb"))
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}")
    st.stop()

# =========================
# USER INPUTS
# =========================
no_of_dependents = st.number_input(
    "Number of Dependents",
    min_value=0,
    max_value=10,
    value=0
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

income_annum = st.number_input(
    "Annual Income",
    min_value=0,
    value=500000
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0,
    value=1000000
)

loan_term = st.number_input(
    "Loan Term",
    min_value=0,
    value=12
)

cibil_score = st.number_input(
    "CIBIL Score",
    min_value=300,
    max_value=900,
    value=700
)

residential_assets_value = st.number_input(
    "Residential Assets Value",
    min_value=0,
    value=0
)

commercial_assets_value = st.number_input(
    "Commercial Assets Value",
    min_value=0,
    value=0
)

luxury_assets_value = st.number_input(
    "Luxury Assets Value",
    min_value=0,
    value=0
)

bank_asset_value = st.number_input(
    "Bank Asset Value",
    min_value=0,
    value=0
)

# =========================
# PREDICTION
# =========================
if st.button("Predict Loan Status"):
    try:
        # Encode categorical inputs
        education_encoded = encoders["education"].transform([education])[0]
        self_employed_encoded = encoders["self_employed"].transform([self_employed])[0]

        input_data = pd.DataFrame({
            "no_of_dependents": [no_of_dependents],
            "education": [education_encoded],
            "self_employed": [self_employed_encoded],
            "income_annum": [income_annum],
            "loan_amount": [loan_amount],
            "loan_term": [loan_term],
            "cibil_score": [cibil_score],
            "residential_assets_value": [residential_assets_value],
            "commercial_assets_value": [commercial_assets_value],
            "luxury_assets_value": [luxury_assets_value],
            "bank_asset_value": [bank_asset_value]
        })

        prediction = model.predict(input_data)[0]

        result = encoders["loan_status"].inverse_transform([prediction])[0]

        if result.lower().strip() == "approved":
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

    except Exception as e:
        st.error(f"Error: {e}")