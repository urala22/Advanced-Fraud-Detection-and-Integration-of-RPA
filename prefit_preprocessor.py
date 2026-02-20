# prefit_preprocessor.py  (REPLACE the whole file with this)

import json
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from utils.data_utils import get_client_file, ARTIFACT_DIR, PREPROCESSOR_PATH

FIT_COLS_PATH = ARTIFACT_DIR / "fit_columns.json"

def main():
    # Build a union of features across all clients (excluding the target)
    frames = []
    for cid in [1, 2, 3, 4, 5]:
        df = pd.read_csv(get_client_file(cid))
        frames.append(df.drop(columns=["fraud_bool"]))
    X_all = pd.concat(frames, axis=0, ignore_index=True)  # <-- union of columns

    # Save the exact feature column order used for fitting
    fit_columns = X_all.columns.tolist()

    # Infer column types
    cat_cols = [c for c in X_all.columns if X_all[c].dtype == "object"]
    num_cols = [c for c in X_all.columns if c not in cat_cols]

    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    # OneHotEncoder: scikit-learn >= 1.4 uses sparse_output; fall back if needed
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    # Fit preprocessor without labels
    pre.fit(X_all)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, PREPROCESSOR_PATH)
    with open(FIT_COLS_PATH, "w") as f:
        json.dump(fit_columns, f)

    print(f"Saved preprocessor to {PREPROCESSOR_PATH}")
    print(f"Saved fitted column list to {FIT_COLS_PATH}")

if __name__ == "__main__":
    main()
