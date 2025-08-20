import streamlit as st
import joblib
import numpy as np

# Model + Scaler load
model, scaler = joblib.load("loan_model.pkl")

st.title("🏦 Loan Approval Predictor")

income = st.number_input("Applicant Income", min_value=0)
credit = st.slider("Credit Score", 300, 850, 650)
loan = st.number_input("Loan Amount", min_value=0)

if st.button("Check Loan Approval"):
    # Input prepare
    input_data = np.array([[income, credit, loan]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    result = "✅ Approved" if prediction == 1 else "❌ Rejected"
    st.write("Prediction:", result)
    st.write(f"Confidence: {probability:.2f}")
