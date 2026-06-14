from fastapi import FastAPI
from pydantic import BaseModel
import joblib, pandas as pd, numpy as np

app = FastAPI(title="DataPulse Churn API")
artifact = joblib.load("models/churn_model.pkl")
model = artifact['model']
model_columns = artifact['columns']

class CustomerProfile(BaseModel):
    tenure_months: int
    monthly_charges: float
    total_charges: float
    num_products: int
    has_contract: int
    num_support_calls: int
    avg_daily_usage_gb: float
    late_payments: int
    has_streaming: int
    has_security: int
    payment_method: str   # auto/manual/credit_card/bank_transfer
    internet_service: str # DSL/Fiber/None
    region: str           # North/South/East/West
    age_group: str        # 18-25/26-35/36-50/50+

@app.post("/predict")
def predict_churn(customer: CustomerProfile):
    raw = customer.dict()

    # Feature engineering (mirror features.py)
    raw['charge_per_product'] = raw['monthly_charges'] / raw['num_products']
    raw['support_call_rate'] = raw['num_support_calls'] / (raw['tenure_months'] + 1)
    raw['is_high_value'] = int(raw['monthly_charges'] > 75)
    raw['tenure_bucket'] = int(pd.cut([raw['tenure_months']],
                               bins=[0,12,24,48,72], labels=[0,1,2,3])[0])

    df = pd.DataFrame([raw])
    df = pd.get_dummies(df, columns=['payment_method','internet_service','region','age_group'],
                        drop_first=True)

    # Align with training columns
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[model_columns]

    prob = float(model.predict_proba(df)[0][1])
    label = "CHURN" if prob >= 0.5 else "RETAIN"

    return {
        "churn_probability": round(prob, 4),
        "prediction": label,
        "risk_tier": "High" if prob > 0.7 else ("Medium" if prob > 0.4 else "Low")
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost churn classifier"}