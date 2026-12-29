# Kashf — كشف احتيال بطاقات الائتمان

أنا محمد علي، وده مشروع لكشف عمليات الاحتيال في بطاقات الائتمان على بيانات
حقيقية شديدة عدم التوازن: 492 عملية احتيال بس من أصل 284,807 عملية
(0.17%). التحدي هنا مش بناء نموذج، التحدي هو التقييم الصح: نموذج بيقول
«كل العمليات سليمة» هيحقق دقة 99.83% وهو عديم الفايدة تماماً. عشان كده
المشروع ده مبني حوالين PR-AUC وضبط عتبة القرار (threshold) على بيانات
تحقق منفصلة، ومقارنة 4 طرق مختلفة للتعامل مع عدم التوازن.

النتيجة الحالية على مجموعة اختبار محتجزة (56,962 عملية، منها 99 احتيال):
**PR-AUC = 0.878**، وعند العتبة المضبوطة: **Precision = 0.963**،
**Recall = 0.798** — يعني من 82 تنبيه، 79 احتيال فعلي و3 إنذارات كاذبة بس،
مقابل 20 عملية احتيال عدّت من غير ما تتمسك.

---

## Dataset

- **Source:** OpenML dataset **1597** (`creditcard`) — the ULB (Université
  Libre de Bruxelles) credit-card fraud dataset: 284,807 transactions by
  European cardholders over two days in September 2013, 492 of them fraud
  (0.173%). Downloaded at runtime with
  `sklearn.datasets.fetch_openml(data_id=1597)` into the gitignored `data/`
  folder (~150 MB on first run, cached afterwards). No account needed.
- **Features:** `V1`..`V28` are anonymized PCA components, plus `Amount`.
  The OpenML copy has no `Time` column (the Kaggle copy does); the predict
  CLI/API accepts `Time` in the input JSON for compatibility but does not
  use it as a feature.
- **License/terms:** OpenML lists the dataset for research use; the data is
  **not committed to this repository**. Check the
  [OpenML dataset page](https://www.openml.org/d/1597) for current terms
  before any commercial use.

## Why accuracy is the wrong metric here

A classifier that predicts "legitimate" for every transaction scores
**99.826% accuracy** on the test split while catching **zero** fraud.
Accuracy is dominated by the majority class, so this project reports:

- **PR-AUC (average precision)** — ranking quality for the fraud class;
  the main model-selection metric. Random ranking would score ≈0.0017.
- **ROC-AUC** — reported for completeness, but it looks flattering under
  imbalance (even the weakest model here scores 0.95+).
- **Precision / recall / F1 at a tuned threshold**, with raw confusion
  counts and alert volume, because that is what an operations team feels.

## Method

- Stratified split (seed 42): train 170,884 (295 fraud) /
  validation 56,961 (98 fraud) / test 56,962 (99 fraud).
- `Amount` is `log1p`-transformed (heavily right-skewed); linear models
  additionally standardize all features. Tree ensembles use raw `V*` values.
- Four imbalance strategies compared head to head:
  1. Logistic Regression with `class_weight="balanced"`;
  2. SMOTE oversampling + Logistic Regression (SMOTE inside the pipeline,
     so synthetic samples come from the training fold only);
  3. Random Forest (300 trees, `class_weight="balanced_subsample"`);
  4. Extra Trees (300 trees, `class_weight="balanced"`).
- Model selected by **validation PR-AUC**; decision threshold tuned on the
  **validation** precision–recall curve (max F1). The test set is evaluated
  once, at that threshold.

## Results

Validation (56,961 transactions, 98 fraud):

| Model | PR-AUC | ROC-AUC | Tuned threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (balanced) | 0.685 | 0.980 | ≈1.000 | 0.861 | 0.755 | 0.804 |
| SMOTE + Logistic Regression | 0.685 | 0.979 | ≈1.000 | 0.861 | 0.755 | 0.804 |
| Random Forest (balanced) | 0.799 | 0.954 | 0.350 | 0.894 | 0.776 | 0.831 |
| **Extra Trees (balanced) — selected** | **0.816** | 0.969 | 0.606 | 0.936 | 0.745 | 0.830 |

Test (56,962 transactions, 99 fraud), selected model:

| Metric | Value |
|---|---:|
| PR-AUC (average precision) | **0.878** |
| ROC-AUC | 0.957 |
| Precision @ threshold 0.606 | 0.963 |
| Recall @ threshold 0.606 | 0.798 |
| F1 @ threshold 0.606 | 0.873 |
| Confusion (TN / FP / FN / TP) | 56,860 / 3 / 20 / 79 |
| Alerts raised | 82 |
| Same model @ default 0.5 | P 0.933, R 0.838, F1 0.883, 89 alerts |
| Majority-class "accuracy" | 0.99826 (catches 0 fraud) |

Two honest observations:

- SMOTE did **not** beat plain class weighting for logistic regression
  (PR-AUC 0.685 vs 0.685) — synthetic minority points add little when the
  classes already overlap in PCA space.
- The balanced linear models push probabilities so close to 1 that their
  F1-optimal threshold is ≈1.000; their probabilities are ranking scores,
  not calibrated frequencies. Tree ensembles rank fraud much better
  (PR-AUC 0.80–0.82 vs 0.69) despite lower ROC-AUC — another reason
  PR-AUC is the selection metric here.

Permutation importance (validation, PR-AUC drop) ranks `V14`, `V12`, `V17`,
`V4` and `Amount` highest; see [`feature_importance.csv`](feature_importance.csv).
Full numbers: [`metrics.json`](metrics.json),
[`confusion_matrix.csv`](confusion_matrix.csv),
validation PR curve: [`threshold_curve.csv`](threshold_curve.csv).

## Setup and usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py    # downloads ~150 MB once, trains 4 models (~3-4 min)
python -m kashf predict --file examples/sample_transaction.json
python -m kashf serve --port 8001
curl -X POST localhost:8001/predict -H 'Content-Type: application/json' \
     -d @examples/sample_transaction.json
python -m unittest discover -s tests -v
```

Prediction input is one JSON object with numeric `V1`..`V28` and `Amount`
(`Time` optional, ignored). Output:

```json
{"fraud_probability": 0.0, "threshold": 0.60616, "decision": "legitimate"}  # for the sample file below
```

`examples/sample_transaction.json` is a synthetic all-zeros example that only
demonstrates the input format — it is not a real transaction. The trained
model and its threshold are saved to `artifacts/` (gitignored).

## Project layout

```
kashf/
  features.py   feature schema, transaction validation, threshold decision
  data.py       OpenML download + local cache
  model.py      candidate models, PR-AUC/threshold metrics, predict/save/load
  train.py      split, compare on validation, tune threshold, test once
  cli.py        python -m kashf predict | serve | train
  api.py        stdlib HTTP API (GET /health, POST /predict)
tests/          validation, decision-logic and metric tests on toy data
train.py        entry point
metrics.json / confusion_matrix.csv / threshold_curve.csv / feature_importance.csv
MODEL_CARD.md
```

## Limitations

- **Anonymized PCA features.** `V1`..`V28` cannot be interpreted or mapped
  back to merchant/category signals, and a real deployment would need the
  same PCA transform fitted on its own data.
- **Two days of 2013 data.** Fraud patterns drift; a production system
  needs periodic retraining, delayed-label handling and drift monitoring,
  none of which a static benchmark captures.
- **Small fraud counts.** Validation/test contain only 98/99 fraud cases,
  so PR-AUC and recall have wide confidence intervals — small differences
  between models should not be over-read.
- **Threshold = business decision.** The F1-optimal threshold balances
  precision and recall equally; if a missed fraud costs far more than a
  false alert (usually true), the threshold should be lowered and the
  extra alert volume budgeted for. `threshold_curve.csv` supports that
  trade-off analysis.
- **Probabilities are not calibrated.** Especially for the class-weighted
  models, treat the output as a ranking score compared against the tuned
  threshold, not as a literal fraud probability.

## License

MIT — see [LICENSE](LICENSE). Dataset terms are separate; see above.

— Muhammad Ali
