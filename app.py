# app.py
"""
Streamlit frontend for Hybrid LSTM + XGBoost/LightGBM model.
Put this file in the same directory as:
 - saved_models/hybrid_model.pkl   (preferred)
 - saved_models/residual_model.pkl
 - saved_models/scaler.pkl
 - saved_models/lstm_model.h5      (optional)
 - saved_models/hybrid_results.pkl (optional)
Then run: streamlit run streamlit_app.py
"""

import streamlit as st
import os, joblib, io
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix,
    mean_squared_error, mean_absolute_error
)
import matplotlib.pyplot as plt

st.set_page_config(page_title="Hybrid LSTM+XGB Demo", layout="wide")

# ----------------------
# Helpers
# ----------------------
@st.cache_resource
def try_load_hybrid(path="saved_models/hybrid_model.pkl"):
    """Try to load a unified hybrid wrapper. If fails, return None."""
    try:
        hybrid = joblib.load(path)
        return hybrid
    except Exception as e:
        return None

@st.cache_resource
def load_parts(base_dir="saved_models"):
    """
    Load components separately: residual, scaler, optional LSTM path.
    Return dict with keys: residual, scaler, lstm_path (or None)
    """
    res = {}
    base = Path(base_dir)
    # residual
    for nm in ["residual_model.pkl", "residual.pkl", "xgb_model.pkl", "lgb_model.pkl"]:
        p = base / nm
        if p.exists():
            res['residual'] = joblib.load(p)
            break
    # scaler
    psc = base / "scaler.pkl"
    if psc.exists():
        res['scaler'] = joblib.load(psc)
    else:
        res['scaler'] = None
    # hybrid_results
    pres = base / "hybrid_results.pkl"
    if pres.exists():
        try:
            res['results'] = joblib.load(pres)
        except Exception:
            res['results'] = None
    else:
        res['results'] = None
    # LSTM path
    plstm = base / "lstm_model.h5"
    if plstm.exists():
        res['lstm_path'] = str(plstm)
    else:
        res['lstm_path'] = None
    return res

def make_binary_labels(y_true_cont, y_pred_cont, method='percentile', percentile=75, thresh=None):
    y_true_cont = np.asarray(y_true_cont).ravel()
    y_pred_cont = np.asarray(y_pred_cont).ravel()
    if method == 'percentile':
        cutoff = np.percentile(y_true_cont, percentile)
    elif method == 'threshold':
        if thresh is None:
            raise ValueError("When method='threshold', provide numeric value.")
        cutoff = thresh
    else:
        raise ValueError("method must be 'percentile' or 'threshold'")
    y_true_bin = (y_true_cont >= cutoff).astype(int)
    y_pred_bin = (y_pred_cont >= cutoff).astype(int)
    return y_true_bin, y_pred_bin, y_pred_cont, cutoff

def compute_classification_metrics(y_true_bin, y_pred_bin, y_scores):
    m = {}
    m['accuracy'] = float(accuracy_score(y_true_bin, y_pred_bin))
    m['precision'] = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
    m['recall'] = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
    m['f1'] = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    try:
        m['roc_auc'] = float(roc_auc_score(y_true_bin, y_scores))
    except Exception:
        m['roc_auc'] = float('nan')
    try:
        m['pr_auc'] = float(average_precision_score(y_true_bin, y_scores))
    except Exception:
        m['pr_auc'] = float('nan')
    m['confusion_matrix'] = confusion_matrix(y_true_bin, y_pred_bin)
    return m

def plot_roc_pr(y_true_bin, y_scores, title_prefix='Hybrid'):
    fig, axes = plt.subplots(1,2, figsize=(10,4))
    # ROC
    try:
        fpr, tpr, _ = roc_curve(y_true_bin, y_scores)
        auc_val = roc_auc_score(y_true_bin, y_scores)
        axes[0].plot(fpr, tpr, label=f'ROC AUC={auc_val:.3f}')
        axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].set_title('ROC Curve')
        axes[0].legend()
    except Exception:
        axes[0].text(0.5,0.5,"ROC not available", ha='center')
    # PR
    try:
        prec, rec, _ = precision_recall_curve(y_true_bin, y_scores)
        ap = average_precision_score(y_true_bin, y_scores)
        axes[1].plot(rec, prec, label=f'AP={ap:.3f}')
        axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].set_title('Precision-Recall')
        axes[1].legend()
    except Exception:
        axes[1].text(0.5,0.5,"PR not available", ha='center')
    plt.tight_layout()
    return fig

# ----------------------
# Load models
# ----------------------
st.title("Hybrid LSTM + XGBoost / LightGBM — Inference & Visualization")
st.markdown(
    "Place your saved_models/ folder (containing hybrid_model.pkl or residual_model.pkl, scaler.pkl, lstm_model.h5) in the same directory. "
    "This app will attempt to load a unified hybrid_model.pkl first — if not present, it will load components."
)

with st.spinner("Loading model artifacts..."):
    hybrid = try_load_hybrid("saved_models/hybrid_model.pkl")
    parts = load_parts("saved_models")

if hybrid is not None:
    st.success("Loaded unified wrapper saved_models/hybrid_model.pkl")
    model_source = "hybrid_wrapper"
else:
    if 'residual' in parts and parts['residual'] is not None:
        st.warning("Unified wrapper not found — loaded parts from saved_models/ (residual model + scaler).")
        model_source = "parts"
        # Build a minimal wrapper locally
        class MinimalHybrid:
            def _init_(self, residual, scaler=None, lstm_path=None):
                self.residual = residual
                self.scaler = scaler
                self.lstm_path = lstm_path
                self._lstm = None
            def _load_lstm(self):
                if self.lstm_path is None:
                    return None
                if self._lstm is None:
                    try:
                        from tensorflow.keras.models import load_model
                        self._lstm = load_model(self.lstm_path)
                    except Exception as e:
                        st.error(f"Failed to lazy-load LSTM from {self.lstm_path}: {e}")
                        self._lstm = None
                return self._lstm
            def predict(self, X_for_lstm=None, X_for_residual=None):
                # Apply scaler if present for residual
                Xr = X_for_residual
                if self.scaler is not None and Xr is not None:
                    Xr = self.scaler.transform(Xr)
                y_r = None
                if (self.residual is not None) and (Xr is not None):
                    try:
                        y_r = np.asarray(self.residual.predict(Xr)).reshape(-1)
                    except Exception:
                        y_r = np.asarray(self.residual.predict(Xr)).reshape(-1)
                y_l = None
                if X_for_lstm is not None:
                    lstm = self._load_lstm()
                    if lstm is None:
                        raise ValueError("LSTM not available / failed to load.")
                    y_l = np.asarray(lstm.predict(X_for_lstm)).reshape(-1)
                if (y_l is not None) and (y_r is not None):
                    return y_l + y_r
                elif y_r is not None:
                    return y_r
                elif y_l is not None:
                    return y_l
                else:
                    raise ValueError("No inputs for prediction.")
        hybrid = MinimalHybrid(parts.get('residual'), parts.get('scaler'), parts.get('lstm_path'))
    else:
        st.error("No models found in saved_models/. Please ensure you have either 'hybrid_model.pkl' or 'residual_model.pkl' inside saved_models/.")
        st.stop()

# ----------------------
# Sidebar: data upload & options
# ----------------------
st.sidebar.header("Data & Inference Options")

uploaded = st.sidebar.file_uploader("Upload CSV for residual features & target (optional). If no file, a small dummy will be used.", type=['csv'])
uploaded_npz = st.sidebar.file_uploader("Optional: Upload .npz file containing 'X_lstm' array for combined LSTM inference", type=['npz'])
use_dummy = False
if uploaded is None:
    st.sidebar.info("No CSV uploaded — the app will use a small dummy dataset for demo.")
    use_dummy = True

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    # create a small dummy dataframe - shape compatible with many residual models (n_features=10)
    n_features_default = 10
    df = pd.DataFrame(np.random.randn(100, n_features_default), columns=[f"f{i}" for i in range(n_features_default)])
    df['target'] = (np.random.rand(100) * 400).astype(float)  # synthetic continuous target
    use_dummy = True

st.sidebar.markdown("*Select columns*")
all_cols = list(df.columns)
target_col = st.sidebar.selectbox("Target column (if present; select 'None' if you only want predictions)", [None] + all_cols, index=all_cols.index('target')+1 if 'target' in all_cols else 0)
residual_features = st.sidebar.multiselect("Residual model feature columns (choose columns to feed residual model)", [c for c in all_cols if c != target_col], default=[c for c in all_cols if c != target_col][:10])
st.sidebar.markdown("---")
bin_method = st.sidebar.radio("Binary event method for classification metrics", ('percentile', 'threshold'))
if bin_method == 'percentile':
    perc = st.sidebar.slider("Percentile (positive = top (100 - p)% )", 50, 99, 75)
else:
    perc = None
    threshold_val = st.sidebar.number_input("Numeric threshold (use same units as target)", value=300.0, format="%.5f")

st.sidebar.markdown("---")
n_plot = st.sidebar.number_input("N points for time-series plot", min_value=20, max_value=2000, value=300, step=10)

# ----------------------
# Inference
# ----------------------
st.header("Run inference")

col1, col2 = st.columns([2,1])
with col1:
    st.write("Model ✅:", "Unified wrapper (hybrid_model.pkl)" if model_source=="hybrid_wrapper" else "Built from parts (residual + scaler + optional lstm)")
    st.write("Data preview (first rows):")
    st.dataframe(df.head(6))

with col2:
    run_btn = st.button("Run Inference")

if run_btn:
    # Prepare residual features matrix
    if len(residual_features) == 0:
        st.error("Please select at least one residual feature column.")
    else:
        X_res = df[residual_features].values
        X_lstm = None
        if uploaded_npz is not None:
            try:
                npz = np.load(uploaded_npz)
                if 'X_lstm' in npz:
                    X_lstm = npz['X_lstm']
                    st.success(f"Loaded X_lstm with shape {X_lstm.shape} from .npz")
                else:
                    st.error("Uploaded .npz does not contain 'X_lstm' array. Please save with np.savez('file.npz', X_lstm=arr).")
                    X_lstm = None
            except Exception as e:
                st.error(f"Failed to load uploaded .npz: {e}")
                X_lstm = None
        # Run predict
        try:
            preds = hybrid.predict(X_for_lstm=X_lstm, X_for_residual=X_res)
            preds = np.asarray(preds).ravel()
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        st.success("Prediction finished.")
        out_df = df.copy()
        out_df['prediction'] = preds

        # Regression metrics if target exists
        if target_col is not None:
            y_true = out_df[target_col].values
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            mae = mean_absolute_error(y_true, preds)
            pseudo_acc = 1 - mae
            st.metric("RMSE", f"{rmse:.6f}")
            st.metric("MAE", f"{mae:.6f}")
            st.metric("Pseudo-accuracy (1 - MAE)", f"{pseudo_acc:.6f}")

            # Binarize and compute classification metrics
            if bin_method == 'percentile':
                y_true_bin, y_pred_bin, y_scores, cutoff = make_binary_labels(y_true, preds, method='percentile', percentile=perc)
            else:
                y_true_bin, y_pred_bin, y_scores, cutoff = make_binary_labels(y_true, preds, method='threshold', percentile=None, thresh=threshold_val)
            cm = confusion_matrix(y_true_bin, y_pred_bin)
            cm_df = pd.DataFrame(cm, index=['true_0','true_1'], columns=['pred_0','pred_1'])
            st.write(f"Binary cutoff used: {cutoff:.6f}")
            st.write("Confusion matrix:")
            st.table(cm_df)

            cls_metrics = compute_classification_metrics(y_true_bin, y_pred_bin, y_scores)
            st.write("Classification metrics:")
            st.write(pd.DataFrame({k:[v] for k,v in cls_metrics.items() if k != 'confusion_matrix'}).T.rename(columns={0:'value'}))

            # ROC/PR plot
            fig = plot_roc_pr(y_true_bin, y_scores, title_prefix='Hybrid')
            st.pyplot(fig)

            # Time-series overlay (first N)
            N = min(n_plot, len(y_true))
            fig2, ax = plt.subplots(figsize=(10,3))
            ax.plot(y_true[:N], label='Actual', lw=1.5)
            ax.plot(preds[:N], label='Predicted', lw=1.2, alpha=0.9)
            ax.axhline(cutoff, color='grey', linestyle='--', label='Cutoff')
            ax.set_title('Actual vs Predicted (first N)')
            ax.legend()
            st.pyplot(fig2)

        else:
            st.info("No target column provided — only predictions are shown.")

        # Show sample predictions
        st.subheader("Predictions (first 20 rows)")
        st.dataframe(out_df.head(20))

        # Download CSV
        csv_buf = out_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download predictions CSV", data=csv_buf, file_name="predictions.csv", mime="text/csv")

# ----------------------
# Extras: show saved model info if available
# ----------------------
st.sidebar.markdown("---")
st.sidebar.header("Saved model info")
if parts.get('results') is not None:
    st.sidebar.write("Found hybrid_results.pkl — sample metrics:")
    try:
        res = parts['results']
        # try to pretty print keys
        keys = list(res.keys()) if isinstance(res, dict) else []
        st.sidebar.write(keys)
    except Exception:
        st.sidebar.write("Could not parse hybrid_results.pkl")
else:
    st.sidebar.write("No hybrid_results.pkl found.")

st.sidebar.markdown("App created by assistant — intended for demo / reviewer reproducibility.")
st.sidebar.caption("If you want a single-file inference script or Git-ready repo structure, press the 'Request repo' button below.")
if st.sidebar.button("Request inference.py & repo structure"):
    st.sidebar.success("I will provide an inference.py example and a README (copy-pasteable).")
    st.stop()