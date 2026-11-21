from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.preprocessing import ARTIFACT_VERSION


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError("Model artifact is missing. Run the training commands in the README.")
    artifact = joblib.load(MODEL_PATH)
    if artifact.get("version") != ARTIFACT_VERSION:
        raise RuntimeError("Model artifact uses an older format. Rerun feature export and training.")
    app.state.artifact = artifact
    yield


app = FastAPI(title="DataPulse Churn API", lifespan=lifespan)


class CustomerProfile(BaseModel):
    tenure_months: int = Field(ge=0)
    monthly_charges: float = Field(ge=0, allow_inf_nan=False)
    total_charges: float = Field(allow_inf_nan=False)
    num_products: int = Field(gt=0)
    has_contract: int = Field(ge=0, le=1)
    num_support_calls: int = Field(ge=0)
    avg_daily_usage_gb: float = Field(ge=0, allow_inf_nan=False)
    late_payments: int = Field(ge=0)
    has_streaming: int = Field(ge=0, le=1)
    has_security: int = Field(ge=0, le=1)
    payment_method: str
    internet_service: str
    region: str
    age_group: str


@app.post("/predict")
def predict_churn(customer: CustomerProfile, request: Request):
    artifact = request.app.state.artifact
    features = artifact["preprocessor"].transform(pd.DataFrame([customer.model_dump()]))
    probability = float(artifact["model"].predict_proba(features)[0, 1])

    return {
        "churn_probability": round(probability, 4),
        "prediction": "CHURN" if probability >= 0.5 else "RETAIN",
        "risk_tier": "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost churn classifier"}
