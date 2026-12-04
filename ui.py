"""Interface web Streamlit pour tester l'API de prédiction du churn."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Churn Prediction", page_icon="🏦")
st.title("🏦 Prédiction du churn bancaire")
st.write("Renseigne les informations du client puis clique sur Prédire.")

col1, col2 = st.columns(2)
with col1:
    credit_score = st.number_input("CreditScore", 300, 900, 600)
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.number_input("Age", 18, 100, 40)
    tenure = st.number_input("Tenure (années)", 0, 10, 3)
    balance = st.number_input("Balance", 0.0, 300000.0, 60000.0)
with col2:
    num_products = st.number_input("NumOfProducts", 1, 4, 2)
    has_card = st.selectbox("HasCrCard", ["Oui", "Non"])
    is_active = st.selectbox("IsActiveMember", ["Oui", "Non"])
    salary = st.number_input("EstimatedSalary", 0.0, 300000.0, 50000.0)

if st.button("Prédire"):
    payload = {
        "CreditScore": credit_score,
        "Gender": 1 if gender == "Male" else 0,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active == "Oui" else 0,
        "EstimatedSalary": salary,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()["prediction"]
        if result == 1:
            st.error("⚠️ Ce client risque de quitter la banque (churn = 1).")
        else:
            st.success("✅ Ce client devrait rester (churn = 0).")
    except Exception as e:
        st.error(f"Erreur lors de l'appel à l'API : {e}")
