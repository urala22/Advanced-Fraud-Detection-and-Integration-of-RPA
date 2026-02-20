# client_x.py  — updated to align columns before transform
import numpy as np
import pandas as pd
import joblib
import flwr as fl
from sklearn.linear_model import LogisticRegression
from imblearn.under_sampling import RandomUnderSampler

from utils.logging_utils import get_logger
from utils.data_utils import (
    get_client_file,
    split_X_y,
    PREPROCESSOR_PATH,
    align_to_fit_columns,   # <-- NEW: ensure schema matches preprocessor
)
from utils.model_utils import (
    nd_params_to_sklearn_lr,
    sklearn_lr_params_to_nd,
)

# ======= SET THIS PER FILE =======
CLIENT_ID = 3  # change to 1..5 for client_1.py ... client_5.py
# =================================

LOGGER = get_logger(f"client-{CLIENT_ID}")

# Load shared preprocessor
pre = joblib.load(PREPROCESSOR_PATH)

# Load client data
df = pd.read_csv(get_client_file(CLIENT_ID))
X_df, y = split_X_y(df)

# Align columns to the schema used when fitting the preprocessor
X_df = align_to_fit_columns(X_df)

# Transform features
X = pre.transform(X_df)

# Optional undersampling if extremely imbalanced
pos_rate = y.mean()
LOGGER.info("Client %d loaded: %d rows (fraud rate=%.4f)", CLIENT_ID, len(y), pos_rate)

if pos_rate < 0.02:
    rus = RandomUnderSampler(sampling_strategy=0.2, random_state=42)
    X, y = rus.fit_resample(X, y)
    LOGGER.info(
        "Client %d undersampled to %d rows (new fraud rate=%.4f)",
        CLIENT_ID, len(y), y.mean()
    )

# Logistic Regression (class-weight balanced)
lr = LogisticRegression(
    penalty="l2",
    solver="liblinear",
    class_weight="balanced",
    max_iter=200,
    random_state=42,
)

# Initialize parameter shapes (so get_parameters works before first fit)
n_features = X.shape[1]
lr.coef_ = np.zeros((1, n_features))
lr.intercept_ = np.zeros(1)
lr.classes_ = np.array([0, 1])

class FlowerClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        coef, intercept = sklearn_lr_params_to_nd(lr.coef_, lr.intercept_)
        return [
            coef.astype(np.float64),
            np.array([intercept], dtype=np.float64),
        ]

    def fit(self, parameters, config):
        coef, intercept = parameters
        nd_params_to_sklearn_lr(lr, coef, float(intercept[0]))

        # Local training
        lr.fit(X, y)

        # Return updated params + sample count for weighting
        coef, intercept = sklearn_lr_params_to_nd(lr.coef_, lr.intercept_)
        metrics = {"n_samples": int(len(y))}
        return [
            coef.astype(np.float64),
            np.array([intercept], dtype=np.float64),
        ], len(y), metrics

    def evaluate(self, parameters, config):
        # Server does centralized evaluation; return placeholder
        return 0.0, len(y), {}

def main():
    # in client_X.py -> main()
 fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=FlowerClient())


if __name__ == "__main__":
    main()
