"""Candidate models and imbalance-aware evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FEATURES, decide, validate_transaction

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

AMOUNT_INDEX = FEATURES.index("Amount")
V_INDICES = [i for i, name in enumerate(FEATURES) if name != "Amount"]


def _preprocessor(scale: bool) -> ColumnTransformer:
    """log1p the skewed Amount; optionally standardize everything."""
    amount_steps = [("log1p", FunctionTransformer(np.log1p, validate=False))]
    if scale:
        amount_steps.append(("scale", StandardScaler()))
    transformers = [("amount", Pipeline(amount_steps), [AMOUNT_INDEX])]
    if scale:
        transformers.append(("v", StandardScaler(), V_INDICES))
    else:
        transformers.append(("v", "passthrough", V_INDICES))
    return ColumnTransformer(transformers)


def build_model(kind: str, seed: int = 42):
    """Four ways of handling the 0.17% fraud rate, compared head to head."""
    if kind == "logistic_regression_balanced":
        return Pipeline(
            [
                ("prep", _preprocessor(scale=True)),
                ("classifier", LogisticRegression(
                    class_weight="balanced", max_iter=1000, solver="lbfgs")),
            ]
        )
    if kind == "random_forest_balanced":
        return Pipeline(
            [
                ("prep", _preprocessor(scale=False)),
                ("classifier", RandomForestClassifier(
                    n_estimators=300, class_weight="balanced_subsample",
                    min_samples_leaf=2, n_jobs=-1, random_state=seed)),
            ]
        )
    if kind == "extra_trees_balanced":
        return Pipeline(
            [
                ("prep", _preprocessor(scale=False)),
                ("classifier", ExtraTreesClassifier(
                    n_estimators=300, class_weight="balanced",
                    min_samples_leaf=2, n_jobs=-1, random_state=seed)),
            ]
        )
    if kind == "smote_logistic_regression":
        # SMOTE lives inside the pipeline so synthetic minority samples are
        # generated from the training fold only, never from validation/test.
        return ImbPipeline(
            [
                ("prep", _preprocessor(scale=True)),
                ("smote", SMOTE(random_state=seed)),
                ("classifier", LogisticRegression(max_iter=1000, solver="lbfgs")),
            ]
        )
    raise ValueError(f"unknown model kind: {kind!r}")


MODEL_KINDS = [
    "logistic_regression_balanced",
    "smote_logistic_regression",
    "random_forest_balanced",
    "extra_trees_balanced",
]


def score_at_threshold(y_true, y_score, threshold: float) -> dict:
    """Precision/recall/F1 and confusion counts at one decision threshold."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "alerts": int(tp + fp),
    }


def ranking_metrics(y_true, y_score) -> dict:
    """Threshold-free metrics that stay meaningful under class imbalance."""
    return {
        "pr_auc_average_precision": round(
            float(average_precision_score(y_true, y_score)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
    }


def tune_threshold(y_true, y_score) -> tuple[float, dict]:
    """Pick the threshold maximizing F1 on the given (validation) scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision/recall have one extra element (the threshold=1 endpoint).
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12)
    best = int(np.argmax(f1))
    threshold = float(thresholds[best])
    return threshold, score_at_threshold(y_true, y_score, threshold)


def predict_transaction(model, threshold: float, payload: dict) -> dict:
    X = validate_transaction(payload)
    probability = float(model.predict_proba(X)[0, list(model.classes_).index(1)])
    return decide(probability, threshold)


def save_model(model, metadata: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_model() -> tuple[object, dict]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"trained model not found in {ARTIFACTS_DIR}; run `python train.py` first")
    return joblib.load(MODEL_PATH), json.loads(
        METADATA_PATH.read_text(encoding="utf-8"))
