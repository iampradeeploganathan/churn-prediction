import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
import matplotlib.pyplot as plt

# -----------------------------
# Load artifacts
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction")

st.divider()

# -----------------------------
# Inputs
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)

with col2:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])

# -----------------------------
# Build input
# -----------------------------
row = {col: 0 for col in columns}

if "Tenure Months" in row:
    row["Tenure Months"] = tenure

if "Monthly Charges" in row:
    row["Monthly Charges"] = monthly_charges

def set_if_exists(name):
    if name in row:
        row[name] = 1

if contract == "One year":
    set_if_exists("Contract_One year")
elif contract == "Two year":
    set_if_exists("Contract_Two year")

if internet == "Fiber optic":
    set_if_exists("Internet Service_Fiber optic")

input_df = pd.DataFrame([row])[columns]

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    prob = model.predict_proba(input_df)[0][1]

    st.subheader(f"Churn Probability: {prob:.2f}")

    if prob > 0.7:
        st.error("🚨 High Risk")
    elif prob > 0.3:
        st.warning("⚠️ Medium Risk")
    else:
        st.success("✅ Low Risk")

    st.progress(int(prob * 100))

    # -----------------------------
    # Feature Importance
    # -----------------------------
    st.subheader("🔍 Key Drivers")

    importances = model.feature_importances_

    df = pd.DataFrame({
        "Feature": columns,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(8)

    fig, ax = plt.subplots()
    ax.barh(df["Feature"], df["Importance"])
    ax.invert_yaxis()

    st.pyplot(fig)