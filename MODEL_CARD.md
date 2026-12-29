# Model card — Kashf credit-card fraud detection

## Model
Extra Trees ensemble (300 trees, `class_weight="balanced"`,
`min_samples_leaf=2`) over `V1`..`V28` + `log1p(Amount)`, with a decision
threshold of 0.606 tuned for maximum F1 on validation data. Selected over
balanced logistic regression, SMOTE + logistic regression and a balanced
random forest by validation PR-AUC.

## Intended use
Scoring card transactions for fraud review prioritization: flagging a small,
high-precision alert queue for human analysts. Not intended as an automatic
block/allow decision on its own, and not validated outside the ULB data
distribution.

## Training data
OpenML dataset 1597 (ULB credit-card fraud): 284,807 European card
transactions from two days in September 2013, 492 fraud (0.173%). Features
are anonymized PCA components plus Amount; no cardholder identifiers.
Downloaded at runtime via `fetch_openml(data_id=1597)`; never redistributed
in this repository.

## Evaluation
Stratified train/validation/test = 170,884 / 56,961 / 56,962
(295 / 98 / 99 fraud), seed 42. Selection and threshold tuning on validation
only; test evaluated once. Test PR-AUC 0.878, ROC-AUC 0.957; at the tuned
threshold precision 0.963, recall 0.798, F1 0.873
(TN 56,860 / FP 3 / FN 20 / TP 79). A majority-class classifier would score
99.826% accuracy while catching no fraud, which is why accuracy is not used.

## Limitations and risks
- Only ~100 fraud cases in each evaluation split: metrics have wide
  uncertainty and will move between samples.
- Concept drift is guaranteed in fraud; the 2013 patterns will not match
  current fraud. Retraining and monitoring are required in any real use.
- PCA-anonymized features prevent explanation of individual alerts beyond
  feature-importance rankings (V14, V12, V17, V4, Amount matter most).
- False negatives (20/99 fraud missed at the tuned threshold) are the
  expensive error; lowering the threshold trades more analyst workload for
  higher recall. That trade-off is a business decision, documented in
  `threshold_curve.csv`.
- Output scores are not calibrated probabilities.

## Reproducibility
`pip install -r requirements.txt && python train.py` (seed 42; first run
downloads ~150 MB from OpenML, training takes a few minutes). Full metrics
and split accounting are in `metrics.json`.
