# Credit Risk Prediction

A multi-stage credit-default prediction study comparing feature-engineering
strategies and gradient-boosted / random-forest models across datasets of very
different sizes, with threshold tuning for the business objective and SHAP-based
explainability.

The project is organized as a sequence of self-contained experiment scripts
(`f1`→`f5`, then `final_for_*`), each building on the previous stage's findings.
Every finished run writes its metrics to `reports/results/` as JSON, and those
saved JSON files are the source of the numbers quoted below.

---

## Results

All metrics below are read directly from the committed run artifacts in
[`credit-risk-system/reports/results/`](credit-risk-system/reports/results/).
They are **validation** metrics (hold-out split), not leaderboard claims.

### Taiwan "Default of Credit Card Clients" dataset (RandomForest)

Feature-engineering ablation on the UCI Taiwan dataset (n = 5,993 validation
rows). AUC is threshold-independent; F1 is reported at the threshold that
maximizes validation F1.

| FE version | ROC-AUC | Best F1 | Threshold | Precision | Recall | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| v0 (baseline) | 0.754 | 0.524 | 0.45 | 0.498 | 0.553 | `rf_taiwan_v0_results.json` |
| **v1** | **0.772** | 0.532 | 0.49 | 0.528 | 0.536 | `rf_taiwan_v1_results.json` |
| v2 | 0.767 | 0.529 | 0.41 | 0.529 | 0.529 | `rf_taiwan_v2_results.json` |
| v3 | 0.766 | 0.530 | 0.31 | 0.481 | 0.589 | `rf_taiwan_v3_results.json` |

Feature set **v1** gave the best ROC-AUC (0.772); further feature additions
(v2, v3) did not improve AUC, and v3 only trades precision for recall by
lowering the decision threshold.

### Large-scale dataset (RandomForest, advanced feature set)

| Dataset | Model | ROC-AUC | F1 @ 0.5 | Best-F1 threshold | Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| credit_500k | RF (advanced_v3) | 0.760 | 0.410 | 0.36 | `rf_500k_model4_results.json` |

The 500k run also demonstrates business-threshold tuning: moving the decision
threshold from 0.50 to 0.36 raises recall from 0.32 to 0.57 at the expected
cost in precision.

---

## Repository layout

```
credit-risk-system/
├── app/                # runnable experiment scripts (the actual pipeline)
│   ├── f1.py … f5.py            # staged experiments (Taiwan dataset)
│   ├── final_for_30k.py        # finalized Taiwan (30k) run
│   ├── final_for_500k.py       # finalized large-dataset run
│   ├── final_for_1M.py         # 1M-row scaling run
│   ├── final_with_shap_for_500k.py   # + SHAP explainability
│   └── matlab version/         # MATLAB re-implementation of the RF baseline
├── reports/results/    # committed metric JSONs (quoted above)
├── notebooks/          # EDA + modeling notebooks per dataset (D1–D3)
└── src/                # intended reusable-package scaffold (see note)
```

> **Note on `src/`.** The `src/` modules (`data_utils`, `features`, `models`,
> `train_pipeline`, …) are an empty scaffold for a future refactor into a
> reusable package. The runnable code today lives in `app/`. The README
> describes the project as it actually is, not as the scaffold implies.

---

## Setup & running

```bash
cd credit-risk-system
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Datasets are not included in this repository.** Place the input CSVs next to
the scripts (or edit the `DATA_PATH` constant at the top of each script):

- Taiwan runs expect `credit_30k.csv` — the UCI
  *Default of Credit Card Clients* dataset
  (target column `default payment next month`; the first descriptor row is
  skipped automatically).
- The large-scale runs expect their pre-engineered feature CSVs
  (e.g. `credit_500k_fe_v1.csv`), which are not publicly redistributed here.

Run a stage, e.g. the finalized Taiwan model:

```bash
python app/final_for_30k.py
```

Each script prints its metrics and writes a JSON summary into
`reports/results/`.

---

## Methods

- **Models:** RandomForest (primary), with LightGBM / CatBoost / LogisticRegression
  baselines in the early stages.
- **Feature engineering:** payment-history and bill/payment-amount aggregates,
  ratio features, and missing-value handling; versioned v0→v3 for ablation.
- **Evaluation:** stratified hold-out split; ROC-AUC plus F1/precision/recall at
  both the default (0.5) and F1-optimal thresholds, with the full confusion
  matrix saved per run.
- **Explainability:** SHAP values in `final_with_shap_for_500k.py`.

## Dependencies

See [`credit-risk-system/requirements.txt`](credit-risk-system/requirements.txt):
numpy, pandas, scikit-learn, lightgbm, catboost, shap, matplotlib, joblib, tqdm.
