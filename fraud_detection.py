"""
Fraud detection using PyOD AutoEncoder on the Kaggle credit card dataset.

Usage:
  python fraud_detection.py --data-path /path/to/creditcard.csv

If --data-path is not provided, the script downloads the dataset using kagglehub.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import kagglehub
import numpy as np
import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def find_csv(dataset_path: Path) -> Path:
    """Find a CSV file in the Kaggle dataset directory."""
    csv_files = list(dataset_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {dataset_path}")

    # Prefer the known credit card file name if present.
    preferred_names = {"creditcard.csv", "credit_card.csv"}
    for csv_file in csv_files:
        if csv_file.name.lower() in preferred_names:
            return csv_file

    # Otherwise, choose the largest CSV file.
    return max(csv_files, key=lambda p: p.stat().st_size)


def load_dataset(path: Optional[str]) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Load dataset and optionally return labels if present."""
    if path:
        csv_path = Path(path).expanduser()
        if not csv_path.exists():
            raise FileNotFoundError(f"Provided --data-path not found: {csv_path}")
    else:
        dataset_root = Path(kagglehub.dataset_download("whenamancodes/fraud-detection"))
        csv_path = find_csv(dataset_root)

    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {csv_path}")
    print(f"Shape: {df.shape}")

    target_col = next((c for c in df.columns if c.lower() == "class"), None)
    if target_col:
        y = df[target_col].astype(int)
        x = df.drop(columns=[target_col])
        return x, y

    return df, None


def estimate_contamination(y: Optional[pd.Series]) -> float:
    """Estimate contamination based on labels or use a safe default."""
    if y is None:
        return 0.001

    rate = float(y.mean())
    # Guard against extreme values for unsupervised settings.
    return min(max(rate, 0.001), 0.2)


def prepare_train_test(
    x: pd.DataFrame, y: Optional[pd.Series]
) -> Tuple[np.ndarray, np.ndarray, Optional[pd.Series]]:
    """Prepare scaled train/test data for the autoencoder."""
    scaler = StandardScaler()

    if y is not None:
        normal_mask = y == 0
        x_train = scaler.fit_transform(x[normal_mask])
        x_test = scaler.transform(x)
        return x_train, x_test, y

    x_train, x_test = train_test_split(x, test_size=0.3, random_state=42)
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    return x_train, x_test, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud detection using PyOD AutoEncoder.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to the credit card CSV file (optional).",
    )
    args = parser.parse_args()

    x, y = load_dataset(args.data_path)
    contamination = estimate_contamination(y)
    x_train, x_test, y_eval = prepare_train_test(x, y)

    model = AutoEncoder(
        hidden_neuron_list=[64, 32, 32, 64],
        epoch_num=30,
        batch_size=256,
        contamination=contamination,
        preprocessing=False,
        random_state=42,
        verbose=1,
    )

    print(f"Training AutoEncoder (contamination={contamination:.4f})...")
    model.fit(x_train)

    scores = model.decision_function(x_test)
    preds = model.predict(x_test)

    print(f"Decision score stats: min={scores.min():.6f}, max={scores.max():.6f}")
    if hasattr(model, "threshold_"):
        print(f"Model threshold: {model.threshold_:.6f}")

    if y_eval is not None:
        roc_auc = roc_auc_score(y_eval, scores)
        pr_auc = average_precision_score(y_eval, scores)

        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC: {pr_auc:.4f}")
        print("Confusion matrix:")
        print(confusion_matrix(y_eval, preds))
        print("Classification report:")
        print(classification_report(y_eval, preds, digits=4))
    else:
        # If labels are missing, show the top outliers.
        top_indices = np.argsort(scores)[-10:][::-1]
        print("Top 10 anomaly scores (index, score):")
        for idx in top_indices:
            print(f"{idx}, {scores[idx]:.6f}")


if __name__ == "__main__":
    main()
