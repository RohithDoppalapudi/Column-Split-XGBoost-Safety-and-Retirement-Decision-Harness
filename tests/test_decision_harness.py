
import unittest

import numpy as np
import pandas as pd

from src.decision_harness import (
    load_decision_harness,
    predict_default,
    validate_input,
)


class TestDecisionHarness(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.threshold = (
            load_decision_harness()
        )

        cls.required_features = list(
            cls.model.feature_names_in_
        )

    def test_prediction_probability_is_valid(self):
        result = predict_default(sample_index=0)

        probability = result["default_probability"]

        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)

    def test_prediction_matches_threshold(self):
        result = predict_default(sample_index=0)

        expected_prediction = int(
            result["default_probability"]
            >= result["selected_threshold"]
        )

        self.assertEqual(
            result["predicted_default"],
            expected_prediction,
        )

    def test_threshold_is_valid(self):
        self.assertGreaterEqual(self.threshold, 0)
        self.assertLessEqual(self.threshold, 1)

    def test_invalid_sample_index(self):
        with self.assertRaises(IndexError):
            predict_default(sample_index=-1)

        with self.assertRaises(IndexError):
            predict_default(
                sample_index=len(self.data)
            )

    def test_missing_feature_is_rejected(self):
        sample = pd.DataFrame(
            [[1, 2, 3]],
            columns=["feature1", "feature2", "feature3"],
        )

        with self.assertRaises(ValueError):
            validate_input(
                sample,
                self.required_features,
            )

    def test_non_numeric_input_is_rejected(self):
        sample = pd.DataFrame(
            [["invalid"] * len(self.required_features)],
            columns=self.required_features,
        )

        with self.assertRaises(ValueError):
            validate_input(
                sample,
                self.required_features,
            )

    def test_infinite_input_is_rejected(self):
        sample = pd.DataFrame(
            np.zeros(
                (1, len(self.required_features))
            ),
            columns=self.required_features,
        )

        sample.iloc[0, 0] = np.inf

        with self.assertRaises(ValueError):
            validate_input(
                sample,
                self.required_features,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
