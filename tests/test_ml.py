import unittest

import pandas as pd

from engine.ml import train_model


class TrainModelHoldoutTests(unittest.TestCase):
    def test_stage2_holdout_is_used_and_target_copy_is_excluded(self):
        train_statuses = ["Approved", "Rejected"] * 20
        holdout_statuses = ["Rejected", "Approved"] * 5
        train_df = pd.DataFrame({
            "income": range(40),
            "loan_status": train_statuses,
            "loan_status_encoded": [int(status == "Approved") for status in train_statuses],
        })
        holdout_df = pd.DataFrame({
            "income": range(100, 110),
            "loan_status": holdout_statuses,
            "loan_status_encoded": [int(status == "Approved") for status in holdout_statuses],
        })
        col_types = {
            "income": "numeric",
            "loan_status": "categorical",
            "loan_status_encoded": "numeric",
        }

        result = train_model(
            train_df,
            "loan_status",
            "binary_classification",
            col_types,
            holdout_df=holdout_df,
        )

        self.assertEqual(result["evaluation_split"], "stage2_holdout")
        self.assertEqual(result["n_train_samples"], len(train_df))
        self.assertEqual(result["n_test_samples"], len(holdout_df))
        self.assertIsNotNone(result["best_model"])
        self.assertEqual(result["feature_cols"], ["income"])
        self.assertIn("loan_status_encoded", result["excluded_target_derived_features"])


if __name__ == "__main__":
    unittest.main()
