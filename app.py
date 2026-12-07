from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.caption("Soft-voting fusion of Random Forest + XGBoost, trained on 284,807 transactions (0.17% fraud).")

BASE = Path(__file__).resolve().parent          # the folder where app.py lives
MODEL_CANDIDATES = [BASE / "model" / "fraud_model.joblib", BASE / "fraud_model.joblib"]
SAMPLE_PATH = BASE / "sample_transactions.csv"


@st.cache_resource
def load_bundle():
    """One file holds everything: the Random Forest, the XGBoost model (stored in XGBoost's portable JSON format),
    the feature names and the Amount scaling numbers."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            bundle = joblib.load(path)
            booster = xgb.Booster()
            booster.load_model(bytearray(bundle["xgb_json"]))
            return bundle["rf"], booster, bundle
    return None


try:
    loaded = load_bundle()
except Exception as error:
    st.error(f"The model file could not be loaded: {error}\n\nCheck that the library versions match requirements.txt.")
    st.stop()
if loaded is None:
    st.error("Model file not found. Put fraud_model.joblib in a folder named 'model' next to this app file, then refresh the page.")
    st.stop()
rf, booster, bundle = loaded
features = bundle["features"]

col_a, col_b = st.columns([1, 1])
uploaded = col_a.file_uploader("Upload a CSV of transactions (same columns as the Kaggle creditcard.csv)", type="csv")
use_sample = col_b.button("Or load the demo sample (350 transactions)")
threshold = st.slider("Fraud probability threshold", 0.05, 0.95, 0.50, 0.05)

data = None
if uploaded is not None:
    data = pd.read_csv(uploaded)
elif use_sample or st.session_state.get("sample"):
    st.session_state["sample"] = True
    data = pd.read_csv(SAMPLE_PATH)

if data is not None:
    missing = [c for c in features if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing[:5]} ...")
        st.stop()

    # Prepare the data the same way as in training: scale the Amount column
    X = data[features].copy()
    X["Amount"] = (X["Amount"] - bundle["amount_mean"]) / bundle["amount_scale"]

    # Soft voting = average of the two models' fraud probabilities
    proba = (rf.predict_proba(X)[:, 1] + booster.predict(xgb.DMatrix(X))) / 2
    out = data.copy()
    out["fraud_probability"] = proba.round(4)
    out["prediction"] = pd.Series(proba >= threshold, index=out.index).map({True: "FRAUD", False: "Legitimate"})

    n_fraud = int((out["prediction"] == "FRAUD").sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Transactions", len(out))
    m2.metric("Flagged as fraud", n_fraud)
    m3.metric("Flagged share", f"{n_fraud / len(out):.1%}")

    c1, c2 = st.columns(2)
    c1.subheader("Fraud vs. legitimate")
    c1.bar_chart(out["prediction"].value_counts())
    c2.subheader("Fraud probability distribution")
    c2.bar_chart(pd.cut(out["fraud_probability"], bins=10).value_counts().sort_index().rename(lambda i: str(i)))

    if "Class" in out.columns:
        caught = int(((out["Class"] == 1) & (out["prediction"] == "FRAUD")).sum())
        total = int((out["Class"] == 1).sum())
        st.info(f"Ground truth in this file: caught {caught} of {total} real fraud cases. (Demo rows may overlap the training data, so this is not the test-set score.)")

    st.subheader("Flagged transactions")
    st.dataframe(out[out["prediction"] == "FRAUD"].sort_values("fraud_probability", ascending=False))
else:
    st.info("Upload a CSV or click the demo sample button to start.")
