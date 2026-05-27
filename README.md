# Predicting Telecom Customer Churn

> A machine learning pipeline that identifies at-risk customers before they leave — built with CatBoost (GPU), LightGBM (CPU), and a blended ensemble, validated through rigorous 5-fold out-of-fold cross-validation.

---

## The Problem

Customer churn costs the telecom industry billions annually. The difference between a customer who stays and one who leaves often comes down to whether the company can identify dissatisfaction *before* it's too late. A reliable churn model lets retention teams focus budget on the right customers at the right time — driving down acquisition costs and protecting recurring revenue.

This project uses 594,194 customer records from Kaggle's playground competition to build exactly that: a model that flags churn risk with high confidence, designed to be interpretable enough for business stakeholders and robust enough for production.

---

## My Approach

### 1. Start Simple, Prove It Works, Then Improve

I trained a **CatBoost model on raw columns only** as a baseline (OOF ROC-AUC: 0.9162). Once the pipeline was stable, I introduced 11 engineered features — charge ratios, log transforms, service usage counts, and interaction flags like `fiber_and_month_to_month` — and retrained. The features version improved to 0.9163.

I selected the best feature set using **5-fold out-of-fold evaluation**, not by looking at the public leaderboard. This gives an honest estimate of generalization and avoids overfitting to the competition metric.

### 2. Two-Model Ensemble for Robustness

I trained a second model — **LightGBM on CPU** — on the same feature set and folds. It scored 0.9165 independently. I then blended the two models at three weight ratios and evaluated each blend on the OOF predictions. The 50/50 blend hit **0.9166**, the strongest score across all experiments:

| Model | OOF ROC-AUC |
|---|---|
| CatBoost Raw (GPU) | 0.9162 |
| CatBoost + Features (GPU) | 0.9163 |
| LightGBM + Features (CPU) | 0.9165 |
| **50/50 Blend** | **0.9166** |

### 3. GPU-Aware, but Not GPU-Dependent

CatBoost targets my local RTX 3050 Laptop GPU for speed. If the GPU is unavailable (wrong CUDA version, driver issues), the pipeline automatically falls back to CPU — no code changes needed. LightGBM stays on CPU by design, giving the ensemble complementary training strategies without resource contention.

### 4. Why This Validation Design Matters

- **Stratified 5-fold CV** preserves the 22.5% churn rate in every fold — no leakage, no imbalance surprises.
- **OOF evaluation** means every training row gets exactly one unbiased prediction. I never peek at test-set labels.
- **All outputs saved with CV scores in filenames** — every run is traceable.

---

## Business Value

A model with ~0.917 ROC-AUC means the difference between random guessing and reliably identifying the top 20% of at-risk customers before they churn. In a real telecom context with 100,000 subscribers and a 2% monthly churn rate:

2,000 leavers per month. Saving even 10% of them through targeted retention (discounts, plan upgrades, loyalty perks) at +$500 ARPU = **$1.2M in preserved annual revenue**.

The features I engineered — like `num_yes_services`, `charge_ratio`, and `fiber_and_month_to_month` — make the model explainable. A business analyst can look at a high-risk customer and immediately understand *why* they're flagged (e.g. high charges relative to tenure, no tech support, month-to-month fiber contract). That explainability is what turns predictions into action.

---

## Skills Demonstrated

- **Feature Engineering** — Charge ratios, log transforms, service count aggregation, Boolean interaction flags
- **Gradient Boosting** — CatBoost with GPU acceleration, LightGBM with categorical encoding
- **Model Ensembling** — Weighted blend tuned on OOF predictions, not leaderboard
- **Validation Design** — Stratified 5-fold CV, OOF ROC-AUC, unbiased model comparison
- **Reproducible Pipelines** — Single notebook/script sequence with deterministic seeds
- **Production Readiness** — GPU/CPU fallback, probability clipping, output validation assertions

---

## Project Structure

```
Predict Customer Churn/
├── Dataset-s6e3/               # Data and all outputs
│   ├── train.csv               (594,194 rows)
│   ├── test.csv                (254,655 rows)
│   ├── sample_submission.csv
│   └── outputs/
│       ├── oof/                # Per-model out-of-fold predictions
│       ├── test_preds/         # Per-model test predictions
│       └── submissions/        # Final Kaggle submission files
├── model/                      # Trained model binaries (.pkl)
├── playground-series-s6e3/
│   └── train_pipeline.ipynb    # Full pipeline notebook (run top to bottom)
├── src/
│   ├── features.py             # Feature engineering and data loading
│   ├── train_catboost.py       # CatBoost GPU training (raw + features)
│   ├── train_lgbm.py           # LightGBM CPU training
│   └── blend.py                # Blend selection and final submission
└── plan.md                     # Original project specification
```

---

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn catboost lightgbm joblib
```

Then open `playground-series-s6e3/train_pipeline.ipynb` and run all cells, or execute the CLI scripts from the project root:

```powershell
python src/train_catboost.py
python src/train_lgbm.py
python src/blend.py
```

**Tech stack**: Python 3.13, CatBoost 1.2, LightGBM 4.6, scikit-learn 1.6, RTX 3050 Laptop GPU
