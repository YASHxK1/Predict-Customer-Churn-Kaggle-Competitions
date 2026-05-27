import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier, Pool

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


def make_catboost_model(task_type):
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "task_type": task_type,
        "iterations": 4000,
        "learning_rate": 0.035,
        "depth": 6,
        "l2_leaf_reg": 6,
        "random_seed": 42,
        "early_stopping_rounds": 200,
        "allow_writing_files": False,
        "verbose": 200,
    }
    if task_type == "GPU":
        params["devices"] = "0"
    else:
        params["thread_count"] = -1
    return CatBoostClassifier(**params)


def train_catboost(train_df, test_df, sub_df, use_features, model_label, feature_label):
    ensure_output_dirs()

    train_df = add_features(train_df) if use_features else train_df.copy()
    test_df = add_features(test_df) if use_features else test_df.copy()

    feature_cols = get_feature_cols(CAT_COLS + NUM_COLS, use_features)
    X = train_df[feature_cols].copy()
    y = train_df["Churn"].values
    X_test = test_df[feature_cols].copy()

    for c in CAT_COLS:
        X[c] = X[c].astype(str)
        X_test[c] = X_test[c].astype(str)

    cat_indices = [i for i, col in enumerate(feature_cols) if col in CAT_COLS]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_scores = []
    use_gpu = True

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        train_pool = Pool(X_tr, y_tr, cat_features=cat_indices)
        val_pool = Pool(X_val, y_val, cat_features=cat_indices)

        task_type = "GPU" if use_gpu else "CPU"
        model = make_catboost_model(task_type)
        try:
            model.fit(train_pool, eval_set=val_pool)
        except Exception as exc:
            if not use_gpu:
                raise
            print(f"GPU fit failed on fold {fold + 1}, falling back to CPU. Error: {exc}")
            use_gpu = False
            model = make_catboost_model("CPU")
            model.fit(train_pool, eval_set=val_pool)

        val_pred = model.predict_proba(val_pool)[:, 1]
        oof_preds[val_idx] = val_pred
        score = roc_auc_score(y_val, val_pred)
        fold_scores.append(score)
        print(f"Fold {fold + 1} ROC-AUC: {score:.6f}")

        test_preds += model.predict_proba(X_test)[:, 1] / 5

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

    print(f"Train shape: {train_df.shape[0]}")
    print(f"Test shape: {test_df.shape[0]}")
    print(f"Target positive rate: {train_df['Churn'].mean():.4f}")

    print("\n=== CatBoost Raw (GPU - original columns) ===")
    cv_raw, oof_raw, test_raw, _ = train_catboost(
        train_df, test_df, sub_df, use_features=False,
        model_label="catboost", feature_label="raw",
    )

    print("\n=== CatBoost Features (GPU - with engineered features) ===")
    cv_feat, oof_feat, test_feat, _ = train_catboost(
        train_df, test_df, sub_df, use_features=True,
        model_label="catboost", feature_label="features",
    )

    print("\n=== Summary ===")
    print(f"CatBoost Raw     CV: {cv_raw:.6f}")
    print(f"CatBoost Features CV: {cv_feat:.6f}")

    if cv_feat > cv_raw:
        print("Features version selected.")
        best_cv = cv_feat
        best_oof = oof_feat
        best_test = test_feat
        best_label = "features"
    else:
        print("Raw version selected.")
        best_cv = cv_raw
        best_oof = oof_raw
        best_test = test_raw
        best_label = "raw"

    np.save(os.path.join(OUTPUT_DIR, "catboost_best_oof.npy"), best_oof)
    np.save(os.path.join(OUTPUT_DIR, "catboost_best_test.npy"), best_test)
    with open(os.path.join(OUTPUT_DIR, "catboost_best_info.txt"), "w") as f:
        f.write(f"label={best_label}\n")
        f.write(f"cv={best_cv:.6f}\n")

    return cv_raw, cv_feat, best_cv, best_label


if __name__ == "__main__":
    main()
