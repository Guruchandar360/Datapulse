# DataPulse — Customer Churn Prediction Pipeline

DataPulse trains an XGBoost classifier on one million synthetic telecom customer records and serves churn predictions through FastAPI.

```text
Synthetic CSV -> chunked SQLite ingestion -> training rows -> fitted preprocessing + XGBoost
Raw API profile -> the same fitted preprocessing -> churn probability and risk tier
```

Training fits the charge threshold and categorical encoder on the training split. The API loads those fitted values and uses the same feature order and calculations for every request. The validation split controls early stopping, and the test split supplies the reported metrics. Those scores describe the synthetic dataset.

## Results

On the held-out test split of 100,000 synthetic profiles:

| Metric | Score |
| --- | ---: |
| ROC-AUC | 0.8843 |
| Churn-class F1 | 0.8549 |
| Accuracy | 92.15% |

## Run locally

From the repository root, install Python 3.11 and run these commands in PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe src/generate_data.py
.venv/Scripts/python.exe src/ingest.py
.venv/Scripts/python.exe src/features.py
.venv/Scripts/python.exe src/train.py
.venv/Scripts/python.exe -m uvicorn api.main:app
```

On macOS or Linux, use `.venv/bin/python`. If you already generated and ingested the data, start with `src/features.py` and retrain. Older model files must be regenerated because the API now expects both the model and its fitted preprocessor. Restart the API after retraining to load the new artifact.

## Try a prediction

Open [the API docs](http://127.0.0.1:8000/docs) or send this JSON to `POST /predict`:

```json
{
  "tenure_months": 6,
  "monthly_charges": 92.5,
  "total_charges": 555.0,
  "num_products": 2,
  "has_contract": 0,
  "num_support_calls": 7,
  "avg_daily_usage_gb": 2.4,
  "late_payments": 3,
  "has_streaming": 1,
  "has_security": 0,
  "payment_method": "manual",
  "internet_service": "Fiber",
  "region": "South",
  "age_group": "18-25"
}
```

The response contains `churn_probability`, `prediction`, and `risk_tier`. Use `GET /health` to check the running server.

## Tests

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The tests check that a profile receives identical features in a batch and on its own, unseen categories preserve the model's feature layout, and a legacy missing internet plan maps to the original `None` plan.
