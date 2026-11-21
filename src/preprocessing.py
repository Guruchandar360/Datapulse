import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FIELDS = (
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_products",
    "has_contract",
    "num_support_calls",
    "avg_daily_usage_gb",
    "late_payments",
    "has_streaming",
    "has_security",
)
CATEGORY_FIELDS = ("payment_method", "internet_service", "region", "age_group")
ARTIFACT_VERSION = 2


class ChurnPreprocessor:
    """Fit training statistics once and reuse them for all predictions."""

    def fit(self, profiles: pd.DataFrame):
        self.high_value_threshold = float(profiles["monthly_charges"].quantile(0.75))
        self.encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        ).fit(self.categories(profiles))
        return self

    def transform(self, profiles: pd.DataFrame) -> np.ndarray:
        numeric = profiles.loc[:, list(NUMERIC_FIELDS)].astype(np.float32)
        numeric["tenure_n"] = numeric["tenure_months"] / 72
        numeric["monthly_n"] = (numeric["monthly_charges"] - 20) / 100
        numeric["support_n"] = numeric["num_support_calls"] / 10
        numeric["late_n"] = numeric["late_payments"] / 5
        numeric["charge_per_product"] = numeric["monthly_charges"] / numeric["num_products"]
        numeric["support_call_rate"] = numeric["num_support_calls"] / (numeric["tenure_months"] + 1)
        numeric["is_high_value"] = profiles["monthly_charges"] > self.high_value_threshold
        numeric["tenure_bucket"] = pd.cut(
            numeric["tenure_months"], bins=[0, 12, 24, 48, np.inf],
            labels=False, include_lowest=True,
        )
        numeric["risk_score"] = (
            -0.5 * numeric["tenure_n"]
            - 0.3 * numeric["has_contract"]
            + 0.4 * numeric["support_n"]
            + 0.3 * numeric["late_n"]
            + 0.1 * numeric["monthly_n"]
        )

        categories = self.encoder.transform(self.categories(profiles))
        return np.column_stack((numeric.to_numpy(dtype=np.float32), categories))

    @staticmethod
    def categories(profiles: pd.DataFrame) -> pd.DataFrame:
        categories = profiles.loc[:, list(CATEGORY_FIELDS)].copy()
        # Earlier ingests could interpret the literal internet plan "None" as SQL NULL.
        categories["internet_service"] = categories["internet_service"].fillna("None")
        return categories
