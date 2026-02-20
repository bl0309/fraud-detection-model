# Fraud Detection with PyOD AutoEncoder

This project trains a PyOD AutoEncoder to detect fraudulent credit card transactions using the Kaggle dataset.

**Requirements**
- Python 3.10+

**Setup**
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r menifest.txt
```

**Run**
If you want the script to download the dataset automatically via `kagglehub`:
```bash
python fraud_detection.py
```

If you already downloaded the CSV, pass the path:
```bash
python fraud_detection.py --data-path "/path/to/creditcard.csv"
```

**Output**
The script prints:
- Dataset shape and load path
- AutoEncoder training progress
- Decision score stats and threshold
- ROC-AUC, PR-AUC, confusion matrix, and classification report (when labels are present)

**Notes**
- `kagglehub` may require Kaggle API credentials. If download fails, download the dataset manually and use `--data-path`.
- The AutoEncoder trains on normal transactions and evaluates across the full dataset when labels are available.
- PyOD’s AutoEncoder uses PyTorch; `torch` is included in `menifest.txt`.
