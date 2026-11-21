import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Keep the original script entry point working while serializing an importable class.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import ARTIFACT_VERSION, ChurnPreprocessor


def train() -> None:
    data = pd.read_csv("data/training_rows.csv", keep_default_na=False)
    # The export represents SQL NULL as an empty CSV field in older databases.
    data["internet_service"] = data["internet_service"].replace("", "None")
    labels = data.pop("churn")
    train_rows, remaining_rows, train_labels, remaining_labels = train_test_split(
        data, labels, test_size=0.2, random_state=42, stratify=labels
    )
    validation_rows, test_rows, validation_labels, test_labels = train_test_split(
        remaining_rows, remaining_labels, test_size=0.5, random_state=42, stratify=remaining_labels
    )

    preprocessor = ChurnPreprocessor().fit(train_rows)
    train_features = preprocessor.transform(train_rows)
    validation_features = preprocessor.transform(validation_rows)
    test_features = preprocessor.transform(test_rows)

    negative = (train_labels == 0).sum()
    positive = (train_labels == 1).sum()
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=negative / positive,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=4,
    )
    model.fit(
        train_features, train_labels,
        eval_set=[(validation_features, validation_labels)], verbose=50,
    )
    test_scores = model.predict_proba(test_features)[:, 1]
    print(classification_report(test_labels, test_scores >= 0.5, digits=4))
    print(f"Held-out ROC-AUC: {roc_auc_score(test_labels, test_scores):.4f}")

    artifact_path = Path("models/churn_model.pkl")
    artifact_path.parent.mkdir(exist_ok=True)
    artifact = {"version": ARTIFACT_VERSION, "model": model, "preprocessor": preprocessor}
    with NamedTemporaryFile(dir=artifact_path.parent, suffix=".tmp", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        joblib.dump(artifact, pending)
        pending.replace(artifact_path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Saved model and fitted preprocessing to {artifact_path}")


if __name__ == "__main__":
    train()
