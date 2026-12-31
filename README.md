# ECG Abnormal Heartbeat Classification (ANN + Streamlit)

An end-to-end deep learning web application that classifies ECG heartbeat signals into five categories using an Artificial Neural Network (ANN) and deploys it on Streamlit Community Cloud with lightweight NumPy inference.

## Heartbeat Categories

| Class ID | Category |
| :--- | :--- |
| 0 | Normal |
| 1 | Supraventricular |
| 2 | Ventricular |
| 3 | Fusion |
| 4 | Unknown |

## Dataset

- **Source:** MIT-BIH Arrhythmia Heartbeat Dataset (`shayanfazeli/heartbeat` on Kaggle)
- **Training Set:** 87,554 samples (split 80/20 into 70,043 training and 17,511 validation samples)
- **Testing Set:** 21,892 samples
- **Input Features:** 187 normalized ECG signal amplitude values per heartbeat (`[0, 1]`)

## Model Architecture & Performance

Trained in Google Colab using TensorFlow/Keras:
- **Architecture:** `Input(187)` -> `Dense(128, ReLU)` -> `Dense(64, ReLU)` -> `Dropout(0.3)` -> `Dense(5, Softmax)` (32,645 parameters)
- **Training Setup:** Adam optimizer, Sparse Categorical Cross-Entropy loss, balanced class weights, `EarlyStopping`, and `ReduceLROnPlateau`

| Metric | Test Score |
| :--- | :--- |
| Accuracy | 90.35% |
| Weighted Precision | 94.28% |
| Weighted Recall | 90.35% |
| Weighted F1-Score | 91.73% |

## Features

- Upload ECG reports in `.csv`, `.xlsx`, `.xls`, or `.txt` format, or paste 187 comma/space-separated values directly.
- Automatic padding/truncation to 187 time steps and min-max normalization.
- Displays predicted heartbeat category, confidence score, ECG waveform plot, and class probability chart.
- Runs fast, lightweight pure-NumPy inference using exported model weights (`ecg_weights.npz`) with no TensorFlow runtime overhead.

## Project Structure

```text
ecg_classification/
├── app.py               # Streamlit web application
├── ecg_weights.npz      # Exported trained ANN weights
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
