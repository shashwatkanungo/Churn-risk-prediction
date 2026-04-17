import sys
from pathlib import Path
from threading import Thread

import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import uvicorn

# Ensure the project root is on sys.path so `src.app` can be imported reliably.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src import app as fastapi_app


st.set_page_config(
    page_title="Churn Risk Dashboard",
    page_icon="",
    layout="wide"
)


def run_api():
    uvicorn.run(fastapi_app.app, host="0.0.0.0", port=8000, log_level="info")


def start_api():
    if "api_thread_started" not in st.session_state:
        api_thread = Thread(target=run_api, daemon=True)
        api_thread.start()
        st.session_state["api_thread_started"] = True


start_api()

API_URL = "http://localhost:8000"

st.title("Credit Card Churn Risk Predictor")
st.caption("Enter customer details to get a real-time churn probability with SHAP explanations.")

# ── Sidebar: customer inputs ──────────────────────────────────────────
st.sidebar.header("Customer details")

age           = st.sidebar.slider("Age", 18, 75, 45)
months_book   = st.sidebar.slider("Months on book", 1, 60, 36)
trans_ct      = st.sidebar.slider("Total transactions (12 mo)", 0, 140, 42)
trans_amt     = st.sidebar.number_input("Total transaction amount ($)", 0, 20000, 1500)
revolving_bal = st.sidebar.number_input("Total revolving balance ($)", 0, 3000, 0)
inactive_mon  = st.sidebar.slider("Inactive months (12 mo)", 0, 6, 3)
contacts      = st.sidebar.slider("Support contacts (12 mo)", 0, 6, 4)
utilization   = st.sidebar.slider("Avg utilization ratio", 0.0, 1.0, 0.0, step=0.01)
open_to_buy   = st.sidebar.number_input("Avg open to buy ($)", 0, 35000, 12000)
rel_count     = st.sidebar.slider("Total products held", 1, 6, 3)
dep_count     = st.sidebar.slider("Dependents", 0, 5, 2)
amt_chng      = st.sidebar.number_input("Amt change Q4/Q1", 0.0, 4.0, 0.6)
ct_chng       = st.sidebar.number_input("Txn count change Q4/Q1", 0.0, 4.0, 0.5)
gender        = st.sidebar.selectbox("Gender", ["M", "F"])
education     = st.sidebar.selectbox("Education", [
    "Uneducated", "High School", "College",
    "Graduate", "Post-Graduate", "Doctorate", "Unknown"
])
marital       = st.sidebar.selectbox("Marital status", [
    "Single", "Married", "Divorced", "Unknown"
])
income        = st.sidebar.selectbox("Income category", [
    "Less than $40K", "$40K - $60K", "$60K - $80K",
    "$80K - $120K", "$120K +", "Unknown"
])
card          = st.sidebar.selectbox("Card category", [
    "Blue", "Silver", "Gold", "Platinum"
])


payload = {
    "Customer_Age": age, "Dependent_count": dep_count,
    "Months_on_book": months_book,
    "Total_Relationship_Count": rel_count,
    "Months_Inactive_12_mon": inactive_mon,
    "Contacts_Count_12_mon": contacts,
    "Total_Revolving_Bal": revolving_bal,
    "Avg_Open_To_Buy": open_to_buy,
    "Total_Amt_Chng_Q4_Q1": amt_chng,
    "Total_Trans_Amt": trans_amt,
    "Total_Trans_Ct": trans_ct,
    "Total_Ct_Chng_Q4_Q1": ct_chng,
    "Avg_Utilization_Ratio": utilization,
    "Gender": gender,
    "Education_Level": education,
    "Marital_Status": marital,
    "Income_Category": income,
    "Card_Category": card
}


# Main part

if st.sidebar.button("Run prediction", type="primary"):
    with st.spinner("Calling model..."):
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    
    prob = result['churn_probability']
    tier = result['risk_tier']
    pred      = result['churn_prediction']
    confidence = result['confidence']
    reasons   = result['top_reasons']

    # color map

    tier_color = {'Low risk': 'green', 'Medium risk': 'orange', 'High risk': 'red'}
    color = tier_color[tier]



    # ── Row 1: KPI cards ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Churn probability", f"{prob:.1%}")
    col2.metric("Risk tier", tier)
    col3.metric("Prediction", "Will churn" if pred else "Will stay")
    col4.metric("Confidence", confidence)


    st.divider()


    # ── Row 2: Gauge + SHAP bar chart ──
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Churn probability")
        fig, ax = plt.subplots(figsize=(4, 0.6))
        ax.barh([""], [1], color='#f0f0f0', height=0.4)
        ax.barh([""], [prob], color=color, height=0.4)
        ax.set_xlim(0, 1)
        ax.axvline(0.3, color='orange', lw=1, linestyle='--')
        ax.axvline(0.6, color='red',    lw=1, linestyle='--')
        ax.set_xlabel("Probability")
        ax.text(prob + 0.02, 0, f"{prob:.1%}", va='center', fontsize=11, color=color)
        fig.tight_layout()
        st.pyplot(fig)

    
    with col_right:
        st.subheader("Top 3 reasons")
        feats  = [r['feature'] for r in reasons]
        svals  = [r['shap_value'] for r in reasons]
        colors = ['#D85A30' if v > 0 else '#1D9E75' for v in svals]

        fig2, ax2 = plt.subplots(figsize=(7, 2.5))
        bars = ax2.barh(feats, svals, color=colors)
        ax2.axvline(0, color='black', lw=0.8)
        ax2.set_xlabel("SHAP value (impact on churn probability)")

        red_p   = mpatches.Patch(color='#D85A30', label='Increases churn risk')
        green_p = mpatches.Patch(color='#1D9E75', label='Decreases churn risk')
        ax2.legend(handles=[red_p, green_p], fontsize=8)
        fig2.tight_layout()
        st.pyplot(fig2)


        # ── Row 3: Reason detail cards ──
    st.subheader("Explanation detail")
    for r in reasons:
        with st.expander(f"{r['feature']} — {r['direction'].replace('_', ' ')}"):
            st.write(r['explanation'])
            st.write(f"Feature value: `{r['value']:.4f}`")
            st.write(f"SHAP impact: `{r['shap_value']:+.4f}`")
else:
    st.info("Adjust the customer details in the sidebar and click **Run prediction**.")
