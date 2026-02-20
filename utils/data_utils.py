# utils/data_utils.py  (REPLACE the whole file with this)

from pathlib import Path
import json
import pandas as pd
import joblib

ARTIFACT_DIR = Path("artifacts")
PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.joblib"
FIT_COLS_PATH = ARTIFACT_DIR / "fit_columns.json"

TARGET_COL = "fraud_bool"  # Kaggle dataset target

def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def split_X_y(df: pd.DataFrame):
    y = df[TARGET_COL].astype(int).values
    X = df.drop(columns=[TARGET_COL])
    return X, y

def get_client_file(client_id: int) -> str:
    mapping = {
        1: "data/Base.csv",
        2: "data/Variant 1.csv",
        3: "data/Variant 2.csv",
        4: "data/Variant 3.csv",
        5: "data/Variant 4.csv",
    }
    return mapping[client_id]

def get_server_test_file() -> str:
    return "data/test_data.csv"

def load_fit_columns():
    with open(FIT_COLS_PATH, "r") as f:
        return json.load(f)

def align_to_fit_columns(X_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure X_df has exactly the columns the preprocessor was fit on.
    Missing columns are added (NaN), extra columns are dropped.
    """
    fit_cols = load_fit_columns()
    # reindex adds any missing columns with NaN and drops extras
    return X_df.reindex(columns=fit_cols)

def load_variant5_test():
    df = load_csv(get_server_test_file())
    X, y = split_X_y(df)
    X = align_to_fit_columns(X)

    pre = joblib.load(PREPROCESSOR_PATH)
    X_t = pre.transform(X)
    return X_t, y
