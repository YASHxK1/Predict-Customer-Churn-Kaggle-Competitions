## Summary

Build a simple, reproducible training pipeline for `playground-series-s6e3` optimized for a local NVIDIA GeForce RTX 3050 Laptop GPU.

Primary strategy:

- Train **CatBoost on GPU** as the main model.
- Add a small, controlled feature set only after the raw model works.
- Train **LightGBM on CPU** as a secondary model.
- Select the final submission by **5-fold out-of-fold ROC-AUC**, not public leaderboard guessing.
- Produce valid Kaggle submission files with `id,Churn` probability output.

No neural networks, heavy stacking, large Optuna tuning, target encoding, or complex ensembles for the first complete version.

## Implementation Changes

Create a compact project structure:

```text
playground-series-s6e3/
  src/
    train_catboost.py
    train_lgbm.py
    features.py
    blend.py
  outputs/
    oof/
    test_preds/
    submissions/
```

Install required packages:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn catboost lightgbm joblib
```

Implement shared behavior:

- Load `train.csv`, `test.csv`, and `sample_submission.csv`.
- Map target: `Churn = Yes -> 1`, `No -> 0`.
- Drop `id` from model features.
- Use fixed validation:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

- Metric: `roc_auc_score`.
- Save OOF predictions, test predictions, fold scores, mean CV score, and submissions.

## Model Plan

### 1. CatBoost GPU Raw Baseline

Train first with original columns only.

Categorical columns:

```text
gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines,
InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling,
PaymentMethod
```

Numeric columns:

```text
tenure, MonthlyCharges, TotalCharges
```

Use this config:

```python
CatBoostClassifier(
    loss_function="Logloss",
    eval_metric="AUC",
    task_type="GPU",
    devices="0",
    iterations=4000,
    learning_rate=0.035,
    depth=6,
    l2_leaf_reg=6,
    random_seed=42,
    early_stopping_rounds=200,
    allow_writing_files=False,
    verbose=200,
)
```

If GPU fails due to CUDA or VRAM issues, fallback config is:

```python
task_type="CPU"
thread_count=-1
```

### 2. CatBoost GPU With Simple Features

Add only these engineered features:

```text
avg_charge = TotalCharges / tenure
charge_delta = MonthlyCharges - avg_charge
charge_ratio = MonthlyCharges / avg_charge
log_total_charges = log1p(TotalCharges)
log_monthly_charges = log1p(MonthlyCharges)
num_yes_services
num_no_services
is_month_to_month
is_electronic_check
fiber_and_month_to_month
month_to_month_and_echeck
```

Service columns for count features:

```text
OnlineSecurity, OnlineBackup, DeviceProtection,
TechSupport, StreamingTV, StreamingMovies
```

Compare against raw CatBoost using the same folds. Keep whichever has better mean OOF ROC-AUC.

### 3. LightGBM CPU Secondary Model

Train LightGBM after CatBoost is stable.

Use the same folds and same selected feature version. Convert categorical columns to pandas `category`.

Starting params:

```python
{
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 3.0,
    "verbosity": -1,
    "seed": 42,
}
```

Train with:

```text
num_boost_round = 5000
early_stopping_rounds = 200
```

### 4. Simple Blend

Create these blend candidates using OOF predictions:

```text
0.75 CatBoost + 0.25 LightGBM
0.65 CatBoost + 0.35 LightGBM
0.50 CatBoost + 0.50 LightGBM
```

Choose the blend with the highest OOF ROC-AUC.

If LightGBM underperforms or does not improve the blend, final submission should be the best CatBoost model alone.

## Output Requirements

Every run should save:

```text
outputs/oof/oof_<model>_<features>_cv<score>.csv
outputs/test_preds/test_<model>_<features>_cv<score>.csv
outputs/submissions/sub_<model_or_blend>_cv<score>.csv
```

Submission format must be:

```csv
id,Churn
594194,0.123456789
594195,0.234567891
```

Validation checks before writing final submission:

- Exactly `254,655` prediction rows.
- `id` order matches `sample_submission.csv`.
- `Churn` contains probabilities, not class labels.
- No missing or infinite values.
- Predictions clipped with:

```python
np.clip(pred, 1e-6, 1 - 1e-6)
```

## Test Plan

Run these checks after implementation:

- Confirm train shape is `594,194` rows and test shape is `254,655` rows.
- Confirm target positive rate is approximately `0.2252`.
- Confirm no `id` column is included in model features.
- Confirm 5 folds preserve class balance.
- Confirm each fold prints ROC-AUC and best iteration.
- Confirm OOF prediction length equals train length.
- Confirm test prediction length equals sample submission length.
- Confirm final submission has columns exactly `id,Churn`.
- Confirm all final `Churn` values are between `0` and `1`.

## Assumptions

- Main success criterion is local 5-fold OOF ROC-AUC.
- RTX 3050 GPU will be used only for CatBoost.
- LightGBM will run on CPU for simplicity and reliability.
- No Optuna, XGBoost, target encoding, deep learning, or complex stacking in the first complete version.
- Public leaderboard is used only as a sanity check after OOF validation selects the candidate.
