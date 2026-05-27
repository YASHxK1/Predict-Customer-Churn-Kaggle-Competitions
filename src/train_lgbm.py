import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from features import (
    load_data, map_target, add_features, get_feature_cols,
    CAT_COLS, NUM_COLS, DATA_DIR, PROJECT_ROOT,
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Dataset-s6e3", "outputs")
OOF_DIR = os.path.join(OUTPUT_DIR, "oof")
TEST_PREDS_DIR = os.path.join(OUTPUT_DIR, "test_preds")
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")


def ensure_output_dirs():
    for path in [OUTPUT_DIR, OOF_DIR, TEST_PREDS_DIR, SUBMISSIONS_DIR]:
        os.makedirs(path, exist_ok=True)


def train_lgbm(train_df, test_df, sub_df, use_features, model_label, feature_label):
    ensure_output_dirs()

    train_df = add_features(train_df) if use_features else train_df.copy()
    test_df = add_features(test_df) if use_features else test_df.copy()

    feature_cols = get_feature_cols(CAT_COLS + NUM_COLS, use_features)
    X = train_df[feature_cols].copy()
    y = train_df["Churn"].values
    X_test = test_df[feature_cols].copy()

    for c in CAT_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")
            X_test[c] = X_test[c].astype("category")

    params = {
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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        dtrain = lgb.Dataset(X_tr, y_tr)
        dval = lgb.Dataset(X_val, y_val, reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=5000,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)],
        )

        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        oof_preds[val_idx] = val_pred
        score = roc_auc_score(y_val, val_pred)
        fold_scores.append(score)
        print(f"Fold {fold + 1} ROC-AUC: {score:.6f}")

        test_preds += model.predict(X_test, num_iteration=model.best_iteration) / 5

    mean_cv = np.mean(fold_scores)
    print(f"\n{model_label} ({feature_label}) Mean CV ROC-AUC: {mean_cv:.6f}")

    oof_preds_clipped = np.clip(oof_preds, 1e-6, 1 - 1e-6)
    test_preds_clipped = np.clip(test_preds, 1e-6, 1 - 1e-6)

    cv_tag = f"{mean_cv:.6f}"
    oof_path = os.path.join(OOF_DIR, f"oof_{model_label}_{feature_label}_cv{cv_tag}.csv")
    test_path = os.path.join(TEST_PREDS_DIR, f"test_{model_label}_{feature_label}_cv{cv_tag}.csv")
    sub_path = os.path.join(SUBMISSIONS_DIR, f"sub_{model_label}_{feature_label}_cv{cv_tag}.csv")

    pd.DataFrame({"oof": oof_preds_clipped}).to_csv(oof_path, index=False)
    pd.DataFrame({"Churn": test_preds_clipped}).to_csv(test_path, index=False)

    sub = sub_df.copy()
    sub["Churn"] = test_preds_clipped
    sub.to_csv(sub_path, index=False)

    joblib.dump(model, os.path.join(OUTPUT_DIR, f"model_{model_label}_{feature_label}.pkl"))

    return mean_cv, oof_preds_clipped, test_preds_clipped, fold_scores


def main():
    train_df, test_df, sub_df = load_data()
    train_df = map_target(train_df)

    with open(os.path.join(OUTPUT_DIR, "catboost_best_info.txt")) as f:
        info = dict(line.strip().split("=") for line in f)

    best_label = info["label"]
    use_features = (best_label == "features")

    print(f"Training LightGBM with feature set: {best_label}")
    train_lgbm(
        train_df, test_df, sub_df, use_features=use_features,
        model_label="lgbm", feature_label=best_label,
    )


if __name__ == "__main__":
    main()
