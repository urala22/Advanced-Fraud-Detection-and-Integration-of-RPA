# Federated Fraud Detection (Flower + Logistic Regression)

This project sets up a **federated learning** experiment using Flower with **5 clients** training **Logistic Regression** on the NeurIPS 2022 Bank Account Fraud dataset.
We handle class imbalance via `class_weight='balanced'` and optional undersampling per-client. The **server** evaluates the **global model** each round using **variant_5.csv** (held-out).

It also includes:
- Structured artifact saving per round (metrics JSON, predictions CSV, ROC/PR/CM plots)
- A **Streamlit dashboard** (`dashboard/app.py`) that shows performance and a fraud-cases table **without sliders**
- A preprocessing **artifact** (`artifacts/preprocessor.joblib`) shared by all clients for consistent feature engineering

## Dataset mapping
- `base.csv` -> client 1
- `variant_1.csv` -> client 2
- `variant_2.csv` -> client 3
- `variant_3.csv` -> client 4
- `variant_4.csv` -> client 5
- `test_data.csv` -> server-side test set

> Put all CSVs in `data/`.

## Quickstart

1. **Install deps**
   ```bash
pip install -r requirements.txt
```

2. **Fit the global preprocessor (no labels used)**
   ```bash
python prefit_preprocessor.py
```
   This creates `artifacts/preprocessor.joblib`.

3. **Run the server** (10 rounds by default)
   ```bash
python server.py
```

4. **Run clients in 5 terminals**
   ```bash
python client_1.py
python client_2.py
python client_3.py
python client_4.py
python client_5.py
```

5. **Open the dashboard**
   ```bash
cd dashboard
streamlit run app.py
```
