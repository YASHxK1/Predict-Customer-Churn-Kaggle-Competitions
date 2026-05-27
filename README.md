# Predict Customer Churn - Kaggle Playground S6E3

This repository contains a reproducible training pipeline for the Kaggle `playground-series-s6e3` customer churn competition. The goal is to predict customer churn probabilities and generate valid Kaggle submission files with `id,Churn` output.

## Project Layout

```text
.
+-- src/
|   +-- features.py
|   +-- train_catboost.py
|   +-- train_lgbm.py
|   +-- blend.py
+-- Dataset-s6e3/
|   +-- train.csv
|   +-- test.csv
|   +-- sample_submission.csv
|   +-- outputs/
|       +-- oof/
|       +-- test_preds/
|       +-- submissions/
+-- outputs/
+-- final submissions/
+-- train_pipeline.ipynb
+-- save_models.ipynb
+-- requirements.txt
```

The repository intentionally includes the current datasets, generated predictions, model artifacts, and submissions so the full local project state is available after cloning.

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running The Pipeline

Run CatBoost first. It attempts GPU training and falls back to CPU if GPU fitting fails:

```bash
python src/train_catboost.py
```

Run LightGBM after CatBoost has written the selected CatBoost metadata:

```bash
python src/train_lgbm.py
```

Blend CatBoost and LightGBM out-of-fold predictions and write the selected final submission:

```bash
python src/blend.py
```

## Current Best Result

The best local blend achieved a 5-fold out-of-fold ROC-AUC of `0.916567`.

Final submission:

```text
final submissions/sub_blend_0.50cb_0.50lgbm_cv0.916567.csv
```
