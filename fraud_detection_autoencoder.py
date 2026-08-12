"""
fraud_detection_autoencoder.py

Hands-On Assignment 4: Use Unsupervised Deep Learning to Detect Fraud with PyOD
---------------------------------------------------------------------------
This script trains an unsupervised AutoEncoder (PyOD) to detect fraudulent
credit card transactions in the anonymized "Credit Card Fraud Detection"
dataset (European cardholders, September 2013).

Dataset columns:
    Time, V1..V28 (PCA components), Amount, Class (0 = normal, 1 = fraud)

Approach:
    1. Load and explore the (highly imbalanced) dataset.
    2. Scale 'Time' and 'Amount' (V1-V28 are already PCA-scaled).
    3. Train the AutoEncoder ONLY on normal (Class = 0) transactions from the
       training split, so the model learns what "normal" spending looks
       like. Fraudulent transactions will not reconstruct well and will
       therefore produce a high reconstruction error (anomaly score).
    4. Evaluate the trained model on a held-out test set that contains both
       normal and fraudulent transactions, using metrics appropriate for
       heavily imbalanced data (ROC-AUC and Average Precision / AUPRC),
       as recommended in the dataset description.
    5. Save plots (reconstruction error distribution, ROC curve,
       Precision-Recall curve, confusion matrix) to the `outputs/` folder
       so they can be screenshotted for the assignment write-up.

Author: <your name here>
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe headless backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)

from pyod.models.auto_encoder import AutoEncoder

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
DATA_PATH = "creditcard.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CONTAMINATION = 0.01     # assumed proportion of anomalies the model expects
EPOCH_NUM = 20
BATCH_SIZE = 256
HIDDEN_NEURON_LIST = [24, 12, 12, 24]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    print(f"Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    print("Class distribution:")
    print(df["Class"].value_counts())
    fraud_pct = df["Class"].mean() * 100
    print(f"Fraudulent transactions: {fraud_pct:.3f}% of all transactions\n")
    return df


def preprocess(df: pd.DataFrame):
    """Scale 'Time' and 'Amount'; V1-V28 are already PCA components."""
    df = df.copy()
    scaler = StandardScaler()
    df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])

    X = df.drop(columns=["Class"]).values
    y = df["Class"].values
    return X, y


def split_data(X, y):
    """
    Stratified train/test split. The AutoEncoder is then trained ONLY on the
    normal transactions found in the training split (unsupervised setting -
    labels are used solely for this filtering step and for evaluation,
    never as a model input).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Keep only normal transactions for training the AutoEncoder
    X_train_normal = X_train[y_train == 0]

    print(f"Training set (normal only): {X_train_normal.shape[0]} samples")
    print(
        f"Test set: {X_test.shape[0]} samples "
        f"({(y_test == 1).sum()} fraud, {(y_test == 0).sum()} normal)\n"
    )
    return X_train_normal, X_test, y_test


def train_autoencoder(X_train_normal: np.ndarray) -> AutoEncoder:
    print("Training PyOD AutoEncoder ...")
    clf = AutoEncoder(
        contamination=CONTAMINATION,
        hidden_neuron_list=HIDDEN_NEURON_LIST,
        epoch_num=EPOCH_NUM,
        batch_size=BATCH_SIZE,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    start = time.time()
    clf.fit(X_train_normal)
    elapsed = time.time() - start
    print(f"Training complete in {elapsed:.1f} seconds.\n")
    return clf


def evaluate(clf: AutoEncoder, X_test: np.ndarray, y_test: np.ndarray):
    print("Scoring test set with reconstruction error (decision_function) ...")
    scores = clf.decision_function(X_test)   # higher score = more anomalous
    y_pred = clf.predict(X_test)             # 0 = normal, 1 = outlier

    roc_auc = roc_auc_score(y_test, scores)
    auprc = average_precision_score(y_test, scores)

    print("\n================ EVALUATION RESULTS ================")
    print(f"ROC-AUC:                    {roc_auc:.4f}")
    print(f"Average Precision (AUPRC):  {auprc:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted) [0=normal,1=fraud]:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=["Normal", "Fraud"], digits=4)
    print(report)
    print("======================================================\n")

    return scores, y_pred, roc_auc, auprc, cm, report


def make_plots(y_test, scores, y_pred, cm, roc_auc, auprc):
    sns.set_style("whitegrid")

    # 1. Reconstruction error distribution by class
    plt.figure(figsize=(8, 5))
    sns.histplot(scores[y_test == 0], bins=80, color="steelblue",
                 label="Normal", stat="density", alpha=0.6)
    sns.histplot(scores[y_test == 1], bins=80, color="crimson",
                 label="Fraud", stat="density", alpha=0.6)
    plt.xlabel("Reconstruction error (anomaly score)")
    plt.ylabel("Density")
    plt.title("AutoEncoder Reconstruction Error by Class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_reconstruction_error_distribution.png"), dpi=150)
    plt.close()

    # 2. ROC curve
    fpr, tpr, _ = roc_curve(y_test, scores)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_roc_curve.png"), dpi=150)
    plt.close()

    # 3. Precision-Recall curve (most meaningful metric for imbalanced data)
    precision, recall, _ = precision_recall_curve(y_test, scores)
    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, color="teal", lw=2, label=f"AUPRC = {auprc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_precision_recall_curve.png"), dpi=150)
    plt.close()

    # 4. Confusion matrix heatmap
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"Plots saved to '{OUTPUT_DIR}/' folder:")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {os.path.join(OUTPUT_DIR, fname)}")


def save_metrics_report(report, roc_auc, auprc, cm):
    """Write a plain-text summary that can be pasted straight into the report."""
    path = os.path.join(OUTPUT_DIR, "metrics_summary.txt")
    with open(path, "w") as f:
        f.write("Fraud Detection - PyOD AutoEncoder - Evaluation Summary\n")
        f.write("=" * 55 + "\n")
        f.write(f"ROC-AUC:                   {roc_auc:.4f}\n")
        f.write(f"Average Precision (AUPRC): {auprc:.4f}\n\n")
        f.write("Confusion Matrix [rows=actual, cols=predicted] [0=normal,1=fraud]:\n")
        f.write(np.array2string(cm) + "\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"\nText summary saved to '{path}'")


def main():
    df = load_data(DATA_PATH)
    X, y = preprocess(df)
    X_train_normal, X_test, y_test = split_data(X, y)

    clf = train_autoencoder(X_train_normal)

    scores, y_pred, roc_auc, auprc, cm, report = evaluate(clf, X_test, y_test)

    make_plots(y_test, scores, y_pred, cm, roc_auc, auprc)
    save_metrics_report(report, roc_auc, auprc, cm)

    print("\nDone. Take a screenshot of this console output and of the plots")
    print("in the 'outputs/' folder to include in your Word document.")


if __name__ == "__main__":
    main()
