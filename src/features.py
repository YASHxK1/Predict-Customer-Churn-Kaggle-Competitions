import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "Dataset-s6e3")

CAT_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

SERVICE_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    return train, test, sub


def map_target(train):
    train["Churn"] = train["Churn"].map({"Yes": 1, "No": 0})
    return train


def add_features(df):
    df = df.copy()

    tenure_safe = df["tenure"].replace(0, 1)
    df["avg_charge"] = df["TotalCharges"] / tenure_safe
    df["charge_delta"] = df["MonthlyCharges"] - df["avg_charge"]
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_charge"].replace(0, np.nan)
    df["charge_ratio"] = df["charge_ratio"].fillna(0)
    df["log_total_charges"] = np.log1p(df["TotalCharges"])
    df["log_monthly_charges"] = np.log1p(df["MonthlyCharges"])

    df["num_yes_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["num_no_services"] = (df[SERVICE_COLS] == "No").sum(axis=1)

    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["is_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["fiber_and_month_to_month"] = (
        (df["InternetService"] == "Fiber optic") & (df["Contract"] == "Month-to-month")
    ).astype(int)
    df["month_to_month_and_echeck"] = (
        (df["Contract"] == "Month-to-month") & (df["PaymentMethod"] == "Electronic check")
    ).astype(int)

    return df


def get_feature_cols(base_cols, use_features):
    feat_cols = list(base_cols)
    if use_features:
        extra = [
            "avg_charge", "charge_delta", "charge_ratio",
            "log_total_charges", "log_monthly_charges",
            "num_yes_services", "num_no_services",
            "is_month_to_month", "is_electronic_check",
            "fiber_and_month_to_month", "month_to_month_and_echeck",
        ]
        feat_cols += extra
    return feat_cols
