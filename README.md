# DataPulse — Customer Churn Prediction Pipeline

End-to-end ML pipeline predicting telecom customer churn on 1M+ records.

## Architecture
Raw CSV → Chunked SQLite Ingestion → Feature Engineering → XGBoost → FastAPI REST API

## Results
- ROC-AUC: 0.8828
- Churn class F1: 0.85
- Accuracy: 92%
- Dataset: 1,000,000 rows | 29% churn rate

## How to Run
```bash
python src/generate_data.py   # Generate 1M row dataset
python src/ingest.py          # Chunk into SQLite (50K rows/chunk)
python src/features.py        # Feature engineering (25 columns)
python src/train.py           # Train XGBoost, save model
uvicorn api.main:app --reload # Start prediction API
```

## Sample API Request
POST http://127.0.0.1:8000/predict

Response:
{"churn_probability": 0.8997, "prediction": "CHURN", "risk_tier": "High"}