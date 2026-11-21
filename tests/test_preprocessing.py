import unittest

import numpy as np
import pandas as pd

from src.preprocessing import ChurnPreprocessor


class ChurnPreprocessorTests(unittest.TestCase):
    def setUp(self):
        self.customer = {
            "tenure_months": 0,
            "monthly_charges": 80.0,
            "total_charges": 80.0,
            "num_products": 2,
            "has_contract": 0,
            "num_support_calls": 6,
            "avg_daily_usage_gb": 2.0,
            "late_payments": 4,
            "has_streaming": 1,
            "has_security": 0,
            "payment_method": "manual",
            "internet_service": "None",
            "region": "West",
            "age_group": "50+",
        }
        self.other = {
            **self.customer,
            "tenure_months": 72,
            "monthly_charges": 110.0,
            "payment_method": "auto",
            "internet_service": "Fiber",
            "region": "East",
            "age_group": "18-25",
        }
        self.batch = pd.DataFrame([self.customer, self.other])
        self.preprocessor = ChurnPreprocessor().fit(self.batch)

    def test_single_request_matches_batch_feature_vector(self):
        batch = self.preprocessor.transform(self.batch)
        single = self.preprocessor.transform(pd.DataFrame([self.customer]))

        np.testing.assert_array_equal(single[0], batch[0])
        self.assertFalse(np.array_equal(batch[0], batch[1]))
        self.assertEqual(self.preprocessor.high_value_threshold, 102.5)
        self.assertTrue(np.isfinite(batch).all())

    def test_unseen_category_keeps_feature_dimensions(self):
        changed = {**self.customer, "payment_method": "new_method"}
        original_features = self.preprocessor.transform(pd.DataFrame([self.customer]))
        changed_features = self.preprocessor.transform(pd.DataFrame([changed]))
        # Only the active indicator for payment method is removed.
        difference = original_features - changed_features
        self.assertEqual(difference.shape, original_features.shape)
        np.testing.assert_array_equal(difference[difference != 0], [1.0])

    def test_legacy_null_internet_plan_matches_none_string(self):
        legacy = {**self.customer, "internet_service": None}
        actual = self.preprocessor.transform(pd.DataFrame([legacy]))
        expected = self.preprocessor.transform(pd.DataFrame([self.customer]))
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
