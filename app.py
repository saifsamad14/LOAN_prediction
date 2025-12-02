# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

st.set_page_config(page_title="Loan Eligibility Predictor", layout="wide")

st.title("Loan Eligibility Predictor")
st.markdown(
    """
Upload a CSV of customer records (each row = one customer) **or** paste a single record as JSON.
The app will load a saved pipeline (preprocessing + model) and produce predictions.
"""
)

# Try a few common model filenames (update if you used a different name)
MODEL_PATHS = [
    "loan_model_pipeline.pkl",
    "loan_pipe_full.pkl",
    "best_loan_model.pkl",
    "/mnt/data/loan_model_pipeline.pkl",
    "/mnt/data/loan_pipe_full.pkl",
    "/mnt/data/best_loan_model.pkl"
]

def load_pipeline():
    for p in MODEL_PATHS:
        path = Path(p)
        if path.exists():
            try:
                pipe = joblib.load(path)
                st.success(f"Loaded pipeline from: {path}")
                return pipe, path
            except Exception as e:
                st.warning(f"Found {path} but failed to load: {e}")
    st.error(
        "Could not find a saved pipeline. Please save your pipeline as one of:\n"
        "loan_model_pipeline.pkl, loan_pipe_full.pkl, or best_loan_model.pkl\n"
        "or upload the pipeline file using the file uploader below."
    )
    return None, None

# Allow user to upload model file if not in working directory
uploaded_model = st.file_uploader("(Optional) Upload your pipeline .pkl file", type=["pkl","joblib"])
pipeline = None
pipeline_path = None

if uploaded_model is not None:
    try:
        pipeline = joblib.load(uploaded_model)
        st.success("Pipeline loaded from uploaded file.")
    except Exception as e:
        st.error(f"Failed to load uploaded pipeline: {e}")

if pipeline is None:
    pipeline, pipeline_path = load_pipeline()

st.markdown("---")

# Data input: CSV upload OR single JSON row
col1, col2 = st.columns([1,1])

with col1:
    st.header("Batch input (CSV)")
    st.markdown("Upload a CSV file with the same columns used during training (raw columns, pipeline handles preprocessing).")
    uploaded_csv = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="csv")

with col2:
    st.header("Single record input (JSON)")
    st.markdown("Paste a JSON object with feature:value pairs (raw columns). Example:")
    example_json = json.dumps({
        "address_state": "PA",
        "application_type":"Individual",
        "emp_length": "5",
        "grade": "B",
        "home_ownership": "RENT",
        "purpose": "debt_consolidation",
        "term": "36 months",
        "verification_status": "Verified",
        "annual_income": 60000,
        "dti": 18.5,
        "installment": 350.0,
        "int_rate": 12.5,
        "loan_amount": 8000,
        "total_acc": 8,
        "total_payment": 9000,
    }, indent=2)
    user_json = st.text_area("Paste JSON here", value=example_json, height=220)

predict_button = st.button("Run prediction")

def do_predict(df_input, pipe):
    # Ensure df_input is a DataFrame
    if not isinstance(df_input, pd.DataFrame):
        st.error("Internal error: input is not a DataFrame.")
        return

    st.write("Input preview:")
    st.dataframe(df_input.head())

    try:
        preds = pipe.predict(df_input)
        probs = pipe.predict_proba(df_input)[:,1] if hasattr(pipe, "predict_proba") else None
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return

    results = df_input.copy()
    results["_pred_eligible"] = preds
    if probs is not None:
        results["_probability_eligible"] = probs

    # Map 1/0 to readable label if possible
    results["_pred_label"] = results["_pred_eligible"].map({1: "Eligible", 0: "Not eligible"})
    st.markdown("### Predictions")
    st.dataframe(results.head(200))

    # Summary metrics for batch (if y_true present in uploaded CSV)
    if "_true_label" in results.columns or "eligible" in results.columns or "loan_status" in results.columns:
        st.markdown("### If true labels are present, basic evaluation:")
        # try to find binary true label column
        if "eligible" in results.columns:
            true = results["eligible"]
        elif "_true_label" in results.columns:
            true = results["_true_label"]
        else:
            true = None
        if true is not None:
            try:
                from sklearn.metrics import classification_report, confusion_matrix
                preds = results["_pred_eligible"]
                st.text(classification_report(true, preds))
                cm = confusion_matrix(true, preds)
                st.write("Confusion matrix:", cm)
            except Exception as e:
                st.write("Could not compute classification metrics:", e)

# If user clicks predict, prepare input and run predictions
if predict_button:
    if pipeline is None:
        st.error("No pipeline loaded. Upload a pipeline or place one of the expected files in the working directory.")
    else:
        if uploaded_csv is not None:
            try:
                df_raw = pd.read_csv(uploaded_csv)
            except Exception as e:
                st.error(f"Failed to read uploaded CSV: {e}")
                df_raw = None
            if df_raw is not None:
                do_predict(df_raw, pipeline)
        else:
            # parse JSON text into a single-row DataFrame
            try:
                parsed = json.loads(user_json)
                if isinstance(parsed, dict):
                    df_row = pd.DataFrame([parsed])
                elif isinstance(parsed, list):
                    df_row = pd.DataFrame(parsed)
                else:
                    st.error("JSON must be an object or a list of objects.")
                    df_row = None
            except Exception as e:
                st.error(f"Invalid JSON: {e}")
                df_row = None

            if df_row is not None:
                do_predict(df_row, pipeline)

st.markdown("---")
st.write("Notes:")
st.write("- The app expects the saved pipeline to include preprocessing (imputation, encoding, scaling).")
st.write("- If you saved only a model (no preprocessing), upload a pipeline that contains preprocessing + model, or modify the app to reconstruct preprocessing steps.")
st.write("- If you get an error during prediction about missing columns, ensure your input uses the same raw column names as during training (e.g., 'emp_length', 'annual_income', 'home_ownership', etc.).")
