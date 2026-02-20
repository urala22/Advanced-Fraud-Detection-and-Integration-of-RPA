import json
from pathlib import Path
import pandas as pd
import streamlit as st
import subprocess
import requests

st.set_page_config(page_title='Federated Fraud Detection — Dashboard', layout='wide')
st.title('Federated Fraud Detection — Evaluation Dashboard')

OUTPUT_DIR = Path('../outputs')

st.sidebar.header('Controls')
round_num = st.sidebar.number_input('Round to load (0 = latest)', min_value=0, value=0, step=1)
top_k = st.sidebar.number_input('Show top-K fraud predictions', min_value=5, value=50, step=5)

def latest_file(prefix: str, ext: str):
    files = sorted(OUTPUT_DIR.glob(f"{prefix}_round_*{ext}"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None

def resolve_path(prefix: str, ext: str):
    if round_num > 0:
        p = OUTPUT_DIR / f"{prefix}_round_{round_num}{ext}"
        return p if p.exists() else None
    else:
        return latest_file(prefix, ext)

metrics_path = resolve_path('metrics', '.json')
preds_path   = resolve_path('predictions', '.csv')
roc_path     = resolve_path('roc', '.png')
pr_path      = resolve_path('pr', '.png')
cm_path      = resolve_path('cm', '.png')

col_info, col_charts = st.columns([1,2], gap='large')

with col_info:
    st.subheader('Summary')
    if metrics_path and metrics_path.exists():
        with open(metrics_path) as f:
            m = json.load(f)
        round_label = round_num if round_num > 0 else 'latest'
        st.markdown(f"""
- **Round**: `{round_label}`
- **ROC-AUC**: **{m['roc_auc']:.4f}**
- **Average Precision (PR-AUC)**: **{m['average_precision']:.4f}**
- **Threshold (used in evaluation)**: **{m['threshold']:.2f}**
""")
        cr = pd.DataFrame(m['report']).T
        st.markdown('**Classification Report (at evaluation threshold)**')
        st.dataframe(cr.style.format(precision=4), use_container_width=True)
    else:
        st.warning('No metrics found yet. Run at least one round to generate outputs.')

with col_charts:
    st.subheader('Evaluation Charts')
    chart_cols = st.columns(3)
    if roc_path and roc_path.exists():
        chart_cols[0].image(str(roc_path), caption='ROC Curve', use_container_width=True)
    if pr_path and pr_path.exists():
        chart_cols[1].image(str(pr_path), caption='Precision-Recall Curve', use_container_width=True)
    if cm_path and cm_path.exists():
        chart_cols[2].image(str(cm_path), caption='Confusion Matrix', use_container_width=True)

st.markdown('---')
st.subheader('Detected Fraud Cases (table)')

if preds_path and preds_path.exists():
    df = pd.read_csv(preds_path)
    if 'y_pred' not in df.columns:
        st.error("predictions CSV missing 'y_pred'. Ensure server saved it via evaluate_and_persist().")
    else:
        fraud_df = df[df['y_pred'] == 1].copy()
        fraud_df.sort_values('y_prob', ascending=False, inplace=True)
        st.caption(f'Showing top {min(top_k, len(fraud_df))} predicted frauds at the evaluation threshold.')
        st.dataframe(fraud_df.head(top_k), use_container_width=True)

        st.download_button(
            'Download fraud cases (CSV)',
            data=fraud_df.to_csv(index=False),
            file_name=f"fraud_cases_round_{round_num if round_num>0 else 'latest'}.csv",
            mime='text/csv'
        )

        # =========================
        # UiPath Orchestrator API Trigger Section
        # =========================
        st.markdown("### ⚙️ Trigger UiPath Orchestrator Process")

        # === Fill these values from your Orchestrator ===
        ORCH_IDENTITY_URL = "https://cloud.uipath.com/identity_/connect/token"
        ORCH_API_TRIGGER_URL = "https://cloud.uipath.com/srishaurala/miniproject/orchestrator_/t/8c296aed-c7a7-42f3-9164-28d44ea2e0af/streamlit"
        CLIENT_ID = "3e29d010-d76e-4d7b-9fd6-ad9fb48dcc49"
        CLIENT_SECRET = "!4ILDXp_tQF~vKq3r4lu#)EaN2adc)KO5!fLqaM4?y5ssYP?)m!ENSzRmD!sdT_u"
        OAUTH_SCOPE = "OR.Execution OR.Jobs OR.Folders"

        def get_orchestrator_token():
            """Authenticate with UiPath Identity to get OAuth token."""
            data = {
                "grant_type": "client_credentials",
                "client_id": "3e29d010-d76e-4d7b-9fd6-ad9fb48dcc49",
                "client_secret": "!4ILDXp_tQF~vKq3r4lu#)EaN2adc)KO5!fLqaM4?y5ssYP?)m!ENSzRmD!sdT_u",
                "scope": OAUTH_SCOPE
            }
            resp = requests.post(ORCH_IDENTITY_URL, data=data, timeout=30)
            resp.raise_for_status()
            return resp.json().get("access_token")

        def trigger_orchestrator_api():
            """Trigger the Orchestrator process via API."""
            token = get_orchestrator_token()
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            }
            # Modify payload if your process expects input arguments
            payload = {}
            resp = requests.post(ORCH_API_TRIGGER_URL, headers=headers, json=payload, timeout=30)
            return resp

        if st.button("Trigger UiPath FraudReporting Process (API)"):
            try:
                response = trigger_orchestrator_api()
                if response.status_code in (200, 201, 202):
                    st.success("✅ UiPath process triggered successfully in Orchestrator.")
                else:
                    st.error(f"❌ Failed: {response.status_code} — {response.text}")
            except Exception as e:
                st.error(f"❌ Error triggering process: {e}")

else:
    st.info('No predictions file found yet.')

st.markdown('---')
st.subheader('Round-by-Round Metrics')
hist = OUTPUT_DIR / 'metrics_history.csv'
if hist.exists():
    hist_df = pd.read_csv(hist)
    st.dataframe(hist_df, use_container_width=True)
else:
    st.caption('Run multiple rounds to populate metrics_history.csv.')
