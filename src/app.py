from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
from src.schemas  import CustomerFeatures, PredictionResponse
from src.predict  import predict_customer

app = FastAPI(
    title="Credit Card Churn Prediction API",
    description="Predicts churn probability with SHAP explanations",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_version": "lgbm_v1"}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    try:
        start   = time.time()
        result  = predict_customer(customer.model_dump())
        latency = round((time.time() - start) * 1000, 2)
        result['latency_ms'] = latency
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
def predict_batch(customers: list[CustomerFeatures]):
    if len(customers) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Batch size limit is 1000 customers"
        )
    return [predict_customer(c.model_dump()) for c in customers]