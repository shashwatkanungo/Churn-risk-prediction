import numpy as np
import pandas as pd
import joblib
import shap

# Load artifacts once at module import — not on every request
model_bundle = joblib.load('models/lgbm_final.pkl')
MODEL        = model_bundle['model']
THRESHOLD    = model_bundle['threshold']
PREPROCESSOR = joblib.load('models/preprocessor.pkl')
EXPLAINER    = shap.TreeExplainer(MODEL)

CATEGORICAL_COLS = [
    'Gender', 'Education_Level', 'Marital_Status',
    'Income_Category', 'Card_Category'
]
NUMERICAL_COLS = [
    'Customer_Age', 'Dependent_count', 'Months_on_book',
    'Total_Relationship_Count', 'Months_Inactive_12_mon',
    'Contacts_Count_12_mon', 'Total_Revolving_Bal',
    'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
    'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
]

FEATURE_EXPLANATIONS = {
    'Total_Trans_Ct':        'Number of transactions in the last 12 months',
    'Total_Trans_Amt':       'Total transaction spend in the last 12 months',
    'Total_Revolving_Bal':   'Current revolving balance on the card',
    'Contacts_Count_12_mon': 'Number of times customer contacted support',
    'Months_Inactive_12_mon':'Number of inactive months in last year',
    'Total_Ct_Chng_Q4_Q1':  'Change in transaction count (Q4 vs Q1)',
    'Avg_Utilization_Ratio': 'Average credit utilization ratio',
    'Inactivity_Score':      'Combined inactivity and contact frequency score',
    'Spend_per_Txn':         'Average spend per transaction',
    'Zero_Revolving_Bal':    'Customer has zero revolving balance',
}

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Spend_per_Txn']       = df['Total_Trans_Amt'] / (df['Total_Trans_Ct'] + 1)
    df['Inactivity_Score']    = df['Months_Inactive_12_mon'] * df['Contacts_Count_12_mon']
    df['Zero_Revolving_Bal']  = (df['Total_Revolving_Bal'] == 0).astype(int)
    return df

NUMERICAL_COLS_FE = NUMERICAL_COLS + [
    'Spend_per_Txn', 'Inactivity_Score', 'Zero_Revolving_Bal'
]
ALL_FEATURES = NUMERICAL_COLS_FE + CATEGORICAL_COLS

def get_risk_tier(prob: float) -> str:
    if prob < 0.3:   return 'Low risk'
    elif prob < 0.6: return 'Medium risk'
    else:            return 'High risk'

def get_confidence(prob: float) -> str:
    dist = abs(prob - 0.5)
    if dist > 0.35:  return 'High confidence'
    elif dist > 0.15: return 'Medium confidence'
    else:             return 'Low confidence'

def predict_customer(customer_dict: dict) -> dict:
    # Build dataframe
    df = pd.DataFrame([customer_dict])
    df = add_engineered_features(df)

    # Preprocess
    X_processed = PREPROCESSOR.transform(df[ALL_FEATURES])

    # Predict
    prob = float(MODEL.predict_proba(X_processed)[0, 1])
    pred = prob >= THRESHOLD

    # SHAP explanation
    shap_vals = EXPLAINER.shap_values(X_processed)
    sv = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]

    # Build top 3 reasons
    top_idx = np.argsort(np.abs(sv))[-3:][::-1]
    reasons = []
    for idx in top_idx:
        feat_name  = ALL_FEATURES[idx]
        shap_val   = float(sv[idx])
        feat_val   = float(X_processed[0, idx])
        direction  = 'increases_churn_risk' if shap_val > 0 else 'decreases_churn_risk'
        explanation = FEATURE_EXPLANATIONS.get(feat_name, feat_name)
        reasons.append({
            'feature':     feat_name,
            'value':       feat_val,
            'shap_value':  round(shap_val, 4),
            'direction':   direction,
            'explanation': explanation
        })

    return {
        'churn_probability': round(prob, 4),
        'churn_prediction':  bool(pred),
        'risk_tier':         get_risk_tier(prob),
        'confidence':        get_confidence(prob),
        'top_reasons':       reasons,
        'model_version':     'lgbm_v1'
    }