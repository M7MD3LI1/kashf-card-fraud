"""Transaction feature schema and input validation.

The OpenML copy of the ULB credit-card dataset (id 1597) contains the 28
anonymized PCA components ``V1``..``V28`` plus ``Amount`` and the target
``Class``. (The Kaggle copy also has a ``Time`` column; the OpenML copy
does not, so ``Time`` is accepted in input JSON for compatibility but is
not used as a feature.)
"""

from __future__ import annotations

import math

import numpy as np

FEATURES: list[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]
OPTIONAL_IGNORED = {"Time"}


class TransactionError(ValueError):
    """Raised when a transaction payload does not match the schema."""


def validate_transaction(payload) -> np.ndarray:
    """Validate one transaction dict and return a (1, 30) float array
    in FEATURES order. Raises TransactionError with a precise message."""
    if not isinstance(payload, dict):
        raise TransactionError("transaction must be a JSON object")
    keys = set(payload)
    missing = [f for f in FEATURES if f not in keys]
    if missing:
        raise TransactionError(f"missing features: {', '.join(missing)}")
    unknown = sorted(keys - set(FEATURES) - OPTIONAL_IGNORED)
    if unknown:
        raise TransactionError(f"unknown features: {', '.join(unknown)}")
    values = []
    for name in FEATURES:
        value = payload[name]
        # bool is a subclass of int; reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TransactionError(f"feature {name} must be a number, got {type(value).__name__}")
        value = float(value)
        if not math.isfinite(value):
            raise TransactionError(f"feature {name} must be finite, got {value}")
        values.append(value)
    if payload["Amount"] < 0:
        raise TransactionError("Amount must be >= 0")
    return np.asarray([values], dtype=float)


def decide(probability: float, threshold: float) -> dict:
    """Apply the tuned decision threshold to a fraud probability."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability out of range: {probability}")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold out of range: {threshold}")
    return {
        "fraud_probability": round(float(probability), 6),
        "threshold": threshold,
        "decision": "fraud" if probability >= threshold else "legitimate",
    }
