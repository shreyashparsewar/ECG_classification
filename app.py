import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="ECG Heartbeat Predictor", layout="centered")

CLASS_NAMES = [
    "Normal",
    "Supraventricular",
    "Ventricular",
    "Fusion",
    "Unknown",
]


@st.cache_resource
def load_weights():
    data = np.load("ecg_weights.npz")
    return [data[f"arr_{i}"] for i in range(6)]


weights = load_weights()


def predict_ecg(X_in, w):
    w1, b1, w2, b2, w3, b3 = w
    h1 = np.maximum(0.0, X_in @ w1 + b1)
    h2 = np.maximum(0.0, h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def preprocess_rows(arr):
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] >= 188:
        arr = arr[:, :187]

    processed = []
    for row in arr:
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        if len(row) < 187:
            row = np.pad(row, (0, 187 - len(row)), mode="constant")
        elif len(row) > 187:
            row = row[:187]
        r_min, r_max = row.min(), row.max()
        if r_max > 1.0 or r_min < 0.0:
            row = (row - r_min) / (r_max - r_min) if r_max > r_min else np.zeros_like(row)
        processed.append(row)
    return np.array(processed, dtype=np.float32)


st.title("ECG Heartbeat Type Predictor")
st.write("Upload an ECG file (CSV, Excel, or TXT) or paste 187 comma/space-separated values.")

uploaded_file = st.file_uploader("Upload ECG Report", type=["csv", "xlsx", "xls", "txt"])
raw_text = st.text_area("Or paste ECG values here", height=100)

if st.button("Predict Heartbeat", type="primary"):
    try:
        arr = None
        if uploaded_file is not None:
            ext = os.path.splitext(uploaded_file.name)[1].lower()
            bio = io.BytesIO(uploaded_file.read())
            if ext in [".xlsx", ".xls"]:
                df = pd.read_excel(bio, header=None)
            elif ext == ".csv":
                df = pd.read_csv(bio, header=None)
            else:
                df = pd.read_csv(bio, header=None, sep=r"[\s,]+", engine="python")
            df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
            arr = df.fillna(0.0).values.astype(np.float32)
        elif raw_text.strip():
            tokens = raw_text.strip().replace(",", " ").replace("\t", " ").split()
            arr = np.array([float(v) for v in tokens], dtype=np.float32).reshape(1, -1)

        if arr is None or arr.size == 0:
            st.warning("Upload an ECG file or paste ECG values first.")
        else:
            X_in = preprocess_rows(arr)
            probs = predict_ecg(X_in, weights)
            preds = np.argmax(probs, axis=1)

            for i, (cls_id, prob_vec) in enumerate(zip(preds, probs), start=1):
                st.write(f"**Beat {i}:** {CLASS_NAMES[int(cls_id)]} ({prob_vec[cls_id] * 100:.2f}%)")

            if len(preds) > 1:
                vals, counts = np.unique(preds, return_counts=True)
                dominant = int(vals[np.argmax(counts)])
                st.success(f"Report Heartbeat Type: {CLASS_NAMES[dominant]} ({counts.max()}/{len(preds)} beats)")

            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(X_in[0])
            ax.set_title(f"Predicted: {CLASS_NAMES[int(preds[0])]} ({probs[0][preds[0]] * 100:.2f}%)")
            ax.set_xlabel("Time Steps")
            ax.set_ylabel("Normalized Amplitude")
            ax.grid(True)
            st.pyplot(fig)

            st.subheader("First Beat Class Probabilities (%)")
            prob_df = pd.DataFrame({
                "Category": CLASS_NAMES,
                "Probability (%)": np.round(probs[0] * 100, 2),
            }).set_index("Category")
            st.bar_chart(prob_df)

    except Exception as e:
        st.error(f"Error processing input: {e}")
