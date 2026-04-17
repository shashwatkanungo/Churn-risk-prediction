#  Request & response models

from pydantic import BaseModel, Field
from typing import Literal

class CustomerFeatures(BaseModel):
    Customer_Age:              int   = Field(..., ge=18, le=100)
    Dependent_count:           int   = Field(..., ge=0, le=10)
    Months_on_book:            int   = Field(..., ge=1)
    Total_Relationship_Count:  int   = Field(..., ge=1, le=6)
    Months_Inactive_12_mon:    int   = Field(..., ge=0, le=12)
    Contacts_Count_12_mon:     int   = Field(..., ge=0, le=12)
    Total_Revolving_Bal:       float = Field(..., ge=0)
    Avg_Open_To_Buy:           float = Field(..., ge=0)
    Total_Amt_Chng_Q4_Q1:      float = Field(..., ge=0)
    Total_Trans_Amt:           float = Field(..., ge=0)
    Total_Trans_Ct:            int   = Field(..., ge=0)
    Total_Ct_Chng_Q4_Q1:       float = Field(..., ge=0)
    Avg_Utilization_Ratio:     float = Field(..., ge=0, le=1)
    Gender:                    Literal['M', 'F']
    Education_Level:           str
    Marital_Status:            str
    Income_Category:           str
    Card_Category:             Literal['Blue', 'Silver', 'Gold', 'Platinum']

    class Config:
        json_schema_extra = {
            "example": {
                "Customer_Age": 45,
                "Dependent_count": 2,
                "Months_on_book": 36,
                "Total_Relationship_Count": 3,
                "Months_Inactive_12_mon": 3,
                "Contacts_Count_12_mon": 4,
                "Total_Revolving_Bal": 0,
                "Avg_Open_To_Buy": 12000,
                "Total_Amt_Chng_Q4_Q1": 0.6,
                "Total_Trans_Amt": 1500,
                "Total_Trans_Ct": 42,
                "Total_Ct_Chng_Q4_Q1": 0.5,
                "Avg_Utilization_Ratio": 0.0,
                "Gender": "F",
                "Education_Level": "Graduate",
                "Marital_Status": "Married",
                "Income_Category": "$60K - $80K",
                "Card_Category": "Blue"
            }
        }

class ShapReason(BaseModel):
    feature:    str
    value:      float
    shap_value: float
    direction:  Literal['increases_churn_risk', 'decreases_churn_risk']
    explanation: str

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction:  bool
    risk_tier:         Literal['Low risk', 'Medium risk', 'High risk']
    confidence:        str
    top_reasons:       list[ShapReason]
    model_version:     str = "lgbm_v1"