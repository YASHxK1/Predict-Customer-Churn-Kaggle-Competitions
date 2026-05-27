import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import load_data, map_target, PROJECT_ROOT

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Dataset-s6e3", "outputs")
SUBMISSIONS_DIR = os.path.join(OUTPUT_DIR, "submissions")


def ensure_output_dirs():
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)


def get_oof_from_file(path):
    return pd.read_csv(path)["oof"].values


def validate_submission(sub_path, sub_ref):
    sub = pd.read_csv(sub_path)
    assert sub.shape[0] == 254655, f"Expected 254655 rows, got {sub.shape[0]}"
    assert list(sub.columns) == ["id", "Churn"], f"Columns mismatch: {list(sub.columns)}"
    assert (sub["id"] == sub_ref["id"]).all(), "id order mismatch"
    assert sub["Churn"].between(0, 1).all(), "Churn values not in [0,1]"
    assert not sub["Churn"].isna().any(), "Churn contains NaN"
    assert not np.isinf(sub["Churn"]).any(), "Churn contains Inf"
    print(f"  Validation passed: {sub_path}")


def main():
    ensure_output_dirs()

    train_df, _, sub_ref = load_data()
    train_df = map_target(train_df)
    y = train_df["Churn"].values

    cb_oof = np.load(os.path.join(OUTPUT_DIR, "catboost_best_oof.npy"))
    cb_test = np.load(os.path.join(OUTPUT_DIR, "catboost_best_test.npy"))

    lgbm_files = [f for f in os.listdir(os.path.join(OUTPUT_DIR, "oof")) if f.startswith("oof_lgbm")]
    if lgbm_files:
        lgbm_file = sorted(lgbm_files)[-1]
        lgbm_oof = get_oof_from_file(os.path.join(OUTPUT_DIR, "oof", lgbm_file))
        lgbm_test_files = [f for f in os.listdir(os.path.join(OUTPUT_DIR, "test_preds")) if f.startswith("test_lgbm")]
        lgbm_test_file = sorted(lgbm_test_files)[-1]
        lgbm_test = pd.read_csv(os.path.join(OUTPUT_DIR, "test_preds", lgbm_test_file))["Churn"].values

        cb_score = roc_auc_score(y, cb_oof)
        lgbm_score = roc_auc_score(y, lgbm_oof)
        print(f"CatBoost OOF ROC-AUC: {cb_score:.6f}")
        print(f"LightGBM OOF ROC-AUC: {lgbm_score:.6f}")

        blends = [
            ("0.75cb_0.25lgbm", 0.75, 0.25),
            ("0.65cb_0.35lgbm", 0.65, 0.35),
            ("0.50cb_0.50lgbm", 0.50, 0.50),
        ]

        best_score = -1
        best_blend_name = None
        best_oof = None
        best_test = None

        for name, w_cb, w_lgbm in blends:
            blend_oof = w_cb * cb_oof + w_lgbm * lgbm_oof
            blend_score = roc_auc_score(y, blend_oof)
            print(f"  Blend {name} OOF ROC-AUC: {blend_score:.6f}")

            if blend_score > best_score:
                best_score = blend_score
                best_blend_name = name
                best_oof = blend_oof
                best_test = w_cb * cb_test + w_lgbm * lgbm_test

        if best_score > cb_score:
            print(f"\nBest blend ({best_blend_name}) improves over CatBoost. Using blend.")
            final_test = np.clip(best_test, 1e-6, 1 - 1e-6)
            final_label = f"blend_{best_blend_name}"
            final_cv = best_score
        else:
            print(f"\nCatBoost alone is best. Using CatBoost only.")
            final_test = np.clip(cb_test, 1e-6, 1 - 1e-6)
            final_label = "catboost_best"
            final_cv = cb_score
    else:
        print("No LightGBM OOF found. Using CatBoost only.")
        final_test = np.clip(cb_test, 1e-6, 1 - 1e-6)
        final_label = "catboost_best"
        final_cv = roc_auc_score(y, cb_oof)

    cv_tag = f"{final_cv:.6f}"
    sub_path = os.path.join(SUBMISSIONS_DIR, f"sub_{final_label}_cv{cv_tag}.csv")
    final_sub = sub_ref.copy()
    final_sub["Churn"] = final_test
    final_sub.to_csv(sub_path, index=False)

    validate_submission(sub_path, sub_ref)
    print(f"\nFinal submission: {sub_path}")
    print(f"Final CV score: {final_cv:.6f}")


if __name__ == "__main__":
    main()
