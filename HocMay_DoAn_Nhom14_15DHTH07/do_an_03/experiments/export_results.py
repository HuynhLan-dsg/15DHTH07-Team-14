"""
DA03 - Trai Tim Ke Chuyen

Xuat ket qua so sanh mo hinh.

Khong viet cung Accuracy va F1.
Doc ket qua tu cac file thuc nghiem.
"""

from pathlib import Path

import pandas as pd


# ==========================================
# 1. DUONG DAN
# ==========================================

RESULTS_DIR = Path("results")

SOURCE_FILE = (
    RESULTS_DIR / "final_model_comparison.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR / "model_comparison.csv"
)


# ==========================================
# 2. KIEM TRA FILE NGUON
# ==========================================

if not SOURCE_FILE.exists():
    raise FileNotFoundError(
        "Chua co final_model_comparison.csv. "
        "Hay chay: python -m experiments.compare_model"
    )


# ==========================================
# 3. DOC KET QUA THUC NGHIEM
# ==========================================

df = pd.read_csv(SOURCE_FILE)

required_columns = [
    "model",
    "accuracy",
    "f1_weighted"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(
            f"Thieu cot {col} trong {SOURCE_FILE}"
        )


# ==========================================
# 4. CHUAN HOA TEN COT
# ==========================================

results = df[
    required_columns
].rename(
    columns={
        "model": "Model",
        "accuracy": "Accuracy",
        "f1_weighted": "F1 Score"
    }
)


# ==========================================
# 5. XUAT CSV
# ==========================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("=" * 50)
print("XUAT KET QUA MO HINH")
print("=" * 50)

print(results.to_string(index=False))

print("\nDa luu:", OUTPUT_FILE)