"""Train, compare and evaluate fraud models honestly under imbalance.

Protocol:
  * stratified 60/20/20 train/validation/test split (seed 42);
  * four candidates compared on validation PR-AUC (average precision);
  * decision threshold tuned on validation only (max F1 on the PR curve);
  * test set touched once, at the tuned threshold (0.5 shown for contrast).

Usage:  python train.py [--seed 42]
Writes: metrics.json, confusion_matrix.csv, threshold_curve.csv,
        feature_importance.csv (repo root);
        artifacts/model.joblib + metadata.json (gitignored).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from .data import REPO_ROOT, load_dataset
from .features import FEATURES
from .model import (
    MODEL_KINDS,
    build_model,
    ranking_metrics,
    save_model,
    score_at_threshold,
    tune_threshold,
)


def _fraud_scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    frame, dataset_stats = load_dataset()
    print(f"dataset: {dataset_stats['rows']} rows, "
          f"{dataset_stats['fraud_rows']} fraud "
          f"({dataset_stats['fraud_rate']:.4%})")
    X = frame[FEATURES].to_numpy(dtype=float)
    y = frame["Class"].to_numpy(dtype=int)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=args.seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=args.seed, stratify=y_rest)
    for name, part in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"{name}: {len(part)} rows, {int(part.sum())} fraud")

    # A model that predicts "legitimate" for everything: the accuracy trap.
    majority_accuracy = float((y_test == 0).mean())

    results, fitted, val_scores = {}, {}, {}
    for kind in MODEL_KINDS:
        model = build_model(kind, seed=args.seed)
        model.fit(X_train, y_train)
        scores = _fraud_scores(model, X_val)
        threshold, at_threshold = tune_threshold(y_val, scores)
        results[kind] = {
            "validation": {
                **ranking_metrics(y_val, scores),
                "tuned_threshold": threshold,
                "at_tuned_threshold": at_threshold,
                "at_0_5": score_at_threshold(y_val, scores, 0.5),
            }
        }
        fitted[kind], val_scores[kind] = model, scores
        print(f"{kind}: val PR-AUC="
              f"{results[kind]['validation']['pr_auc_average_precision']} "
              f"ROC-AUC={results[kind]['validation']['roc_auc']} "
              f"threshold={threshold:.4f}")

    best_kind = max(
        MODEL_KINDS,
        key=lambda k: results[k]["validation"]["pr_auc_average_precision"])
    threshold = results[best_kind]["validation"]["tuned_threshold"]
    print(f"selected: {best_kind} (highest validation PR-AUC)")

    test_scores = _fraud_scores(fitted[best_kind], X_test)
    test_result = {
        **ranking_metrics(y_test, test_scores),
        "at_tuned_threshold": score_at_threshold(y_test, test_scores, threshold),
        "at_0_5": score_at_threshold(y_test, test_scores, 0.5),
    }
    print(f"test: PR-AUC={test_result['pr_auc_average_precision']} "
          f"ROC-AUC={test_result['roc_auc']} "
          f"at threshold {threshold:.4f}: "
          f"P={test_result['at_tuned_threshold']['precision']} "
          f"R={test_result['at_tuned_threshold']['recall']} "
          f"F1={test_result['at_tuned_threshold']['f1']}")

    # Permutation importance on validation data (PR-AUC drop), subsampled
    # for speed but keeping every fraud case.
    rng = np.random.default_rng(args.seed)
    fraud_idx = np.where(y_val == 1)[0]
    legit_idx = rng.choice(np.where(y_val == 0)[0], size=20_000, replace=False)
    sample_idx = np.concatenate([fraud_idx, legit_idx])
    importance = permutation_importance(
        fitted[best_kind], X_val[sample_idx], y_val[sample_idx],
        scoring="average_precision", n_repeats=3, random_state=args.seed)
    ranking = sorted(
        zip(FEATURES, importance.importances_mean, importance.importances_std),
        key=lambda item: item[1], reverse=True)
    with open(REPO_ROOT / "feature_importance.csv", "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["feature", "pr_auc_drop_mean", "pr_auc_drop_std"])
        for name, mean, std in ranking:
            writer.writerow([name, round(float(mean), 6), round(float(std), 6)])

    # Validation PR curve of the selected model (sampled to ~200 points).
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_scores[best_kind])
    step = max(1, len(thresholds) // 200)
    with open(REPO_ROOT / "threshold_curve.csv", "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["threshold", "precision", "recall"])
        for i in range(0, len(thresholds), step):
            writer.writerow([round(float(thresholds[i]), 6),
                             round(float(precision[i]), 4),
                             round(float(recall[i]), 4)])

    cm = test_result["at_tuned_threshold"]["confusion"]
    with open(REPO_ROOT / "confusion_matrix.csv", "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["actual\\predicted", "legitimate", "fraud"])
        writer.writerow(["legitimate", cm["tn"], cm["fp"]])
        writer.writerow(["fraud", cm["fn"], cm["tp"]])

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "dataset": dataset_stats,
        "split": {
            "train_rows": int(len(y_train)), "train_fraud": int(y_train.sum()),
            "validation_rows": int(len(y_val)),
            "validation_fraud": int(y_val.sum()),
            "test_rows": int(len(y_test)), "test_fraud": int(y_test.sum()),
        },
        "majority_class_test_accuracy": round(majority_accuracy, 6),
        "models": results,
        "selected_model": best_kind,
        "selected_threshold": threshold,
        "test": test_result,
        "top_features_by_permutation_importance": [name for name, _, _ in ranking[:10]],
    }
    (REPO_ROOT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_model(fitted[best_kind], {
        "selected_model": best_kind,
        "threshold": threshold,
        "features": FEATURES,
        "seed": args.seed,
        "test_pr_auc": test_result["pr_auc_average_precision"],
    })
    print("wrote metrics.json, confusion_matrix.csv, threshold_curve.csv, "
          "feature_importance.csv, artifacts/model.joblib")
    return metrics


if __name__ == "__main__":
    main()
