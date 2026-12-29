import unittest

import numpy as np

from kashf.features import FEATURES, TransactionError, decide, validate_transaction
from kashf.model import (
    build_model,
    predict_transaction,
    ranking_metrics,
    score_at_threshold,
    tune_threshold,
)


def valid_payload():
    payload = {f"V{i}": 0.1 * i for i in range(1, 29)}
    payload["Amount"] = 99.99
    return payload


class TestValidateTransaction(unittest.TestCase):
    def test_valid_payload_shape_and_order(self):
        X = validate_transaction(valid_payload())
        self.assertEqual(X.shape, (1, 29))
        self.assertEqual(X[0, FEATURES.index("Amount")], 99.99)
        self.assertEqual(X[0, FEATURES.index("V1")], 0.1)

    def test_time_is_accepted_and_ignored(self):
        payload = valid_payload()
        payload["Time"] = 12345
        self.assertEqual(validate_transaction(payload).shape, (1, 29))

    def test_missing_feature_rejected(self):
        payload = valid_payload()
        del payload["V14"]
        with self.assertRaisesRegex(TransactionError, "V14"):
            validate_transaction(payload)

    def test_unknown_feature_rejected(self):
        payload = valid_payload()
        payload["merchant"] = "shop"
        with self.assertRaisesRegex(TransactionError, "merchant"):
            validate_transaction(payload)

    def test_non_numeric_and_bool_rejected(self):
        for bad in ["12.3", True, None]:
            payload = valid_payload()
            payload["V3"] = bad
            with self.assertRaises(TransactionError):
                validate_transaction(payload)

    def test_nan_and_inf_rejected(self):
        for bad in [float("nan"), float("inf")]:
            payload = valid_payload()
            payload["V3"] = bad
            with self.assertRaises(TransactionError):
                validate_transaction(payload)

    def test_negative_amount_rejected(self):
        payload = valid_payload()
        payload["Amount"] = -5
        with self.assertRaises(TransactionError):
            validate_transaction(payload)

    def test_non_object_rejected(self):
        with self.assertRaises(TransactionError):
            validate_transaction([1, 2, 3])


class TestDecide(unittest.TestCase):
    def test_above_threshold_is_fraud(self):
        self.assertEqual(decide(0.9, 0.5)["decision"], "fraud")

    def test_below_threshold_is_legitimate(self):
        self.assertEqual(decide(0.1, 0.5)["decision"], "legitimate")

    def test_exactly_at_threshold_is_fraud(self):
        self.assertEqual(decide(0.5, 0.5)["decision"], "fraud")

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            decide(1.5, 0.5)
        with self.assertRaises(ValueError):
            decide(0.5, 0.0)



class TestMetricsOnToyData(unittest.TestCase):
    def setUp(self):
        # 4 legitimate, 2 fraud; scores rank one fraud top, one fraud third.
        self.y = np.array([0, 0, 0, 0, 1, 1])
        self.scores = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.4])

    def test_score_at_threshold_counts(self):
        result = score_at_threshold(self.y, self.scores, 0.5)
        # predicted fraud: 0.6 (legit) and 0.9 (fraud)
        self.assertEqual(result["confusion"], {"tn": 3, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["alerts"], 2)

    def test_perfect_ranking_gives_pr_auc_one(self):
        metrics = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(metrics["pr_auc_average_precision"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_tune_threshold_finds_best_f1(self):
        threshold, result = tune_threshold(self.y, self.scores)
        # threshold 0.4 catches both frauds with one false alarm: F1 = 0.8
        self.assertAlmostEqual(threshold, 0.4)
        self.assertEqual(result["f1"], 0.8)
        self.assertEqual(result["recall"], 1.0)

    def test_majority_classifier_has_zero_recall_despite_high_accuracy(self):
        y = np.array([0] * 998 + [1] * 2)
        result = score_at_threshold(y, np.zeros(1000), 0.5)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["confusion"]["tn"], 998)


class TestTinyTraining(unittest.TestCase):
    def test_logistic_regression_pipeline_trains_and_scores(self):
        rng = np.random.default_rng(0)
        X_legit = rng.normal(0, 1, size=(400, 29))
        X_fraud = rng.normal(2, 1, size=(20, 29))
        X = np.vstack([X_legit, X_fraud])
        X[:, -1] = np.abs(X[:, -1]) * 50  # Amount column
        y = np.array([0] * 400 + [1] * 20)
        model = build_model("logistic_regression_balanced")
        model.fit(X, y)
        payload = {f"V{i}": 2.0 for i in range(1, 29)}
        payload["Amount"] = 100.0
        result = predict_transaction(model, 0.5, payload)
        self.assertEqual(result["decision"], "fraud")
        self.assertGreater(result["fraud_probability"], 0.5)

    def test_unknown_model_kind_rejected(self):
        with self.assertRaises(ValueError):
            build_model("not-a-model")



if __name__ == "__main__":
    unittest.main()
