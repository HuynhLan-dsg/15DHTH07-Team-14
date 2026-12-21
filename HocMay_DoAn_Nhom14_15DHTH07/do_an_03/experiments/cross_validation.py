"""
DA03 - TRAI TIM KE CHUYEN

5-Fold Cross Validation cho Decision Tree tu viet.

Danh gia:
- Accuracy tung fold
- F1 Weighted tung fold
- Accuracy Mean
- Accuracy Std
- F1 Mean
- F1 Std

Tranh Data Leakage:
- Chia fold truoc khi tien xu ly
- Fit Preprocessor tren Train cua tung fold
- Fit StandardScaler tren Train cua tung fold
- Validation chi duoc transform
"""

import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from data.tien_xu_ly import (
    load_clean_data,
    create_preprocessor
)

from models.decision_tree import DecisionTree


# ==========================================
# 1. DOC DU LIEU
# ==========================================

df = load_clean_data()

# 13 thuoc tinh dau vao
X = df.drop(columns=["num"])

# Nhan phan loai 0-4
y = df["num"].astype(int)


# ==========================================
# 2. CAU HINH CROSS VALIDATION
# ==========================================

N_SPLITS = 5
RANDOM_STATE = 42

MAX_DEPTH = 6
MIN_SAMPLES_SPLIT = 2

kf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ==========================================
# 3. DANH SACH LUU KET QUA
# ==========================================

accuracy_scores = []
f1_scores = []


# ==========================================
# 4. HUAN LUYEN TUNG FOLD
# ==========================================

for fold, (train_idx, val_idx) in enumerate(
    kf.split(X, y),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    # --------------------------------------
    # 4.1. CHIA TRAIN / VALIDATION
    # --------------------------------------

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # --------------------------------------
    # 4.2. TIEN XU LY RIENG TUNG FOLD
    # --------------------------------------

    # Tao preprocessor moi
    preprocessor = create_preprocessor()

    # Chi fit tren Train
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Validation chi transform
    X_val_processed = preprocessor.transform(
        X_val
    )

    # --------------------------------------
    # 4.3. STANDARD SCALER
    # --------------------------------------

    scaler = StandardScaler()

    # Fit tren Train
    X_train_scaled = scaler.fit_transform(
        X_train_processed
    )

    # Validation chi transform
    X_val_scaled = scaler.transform(
        X_val_processed
    )

    # --------------------------------------
    # 4.4. HUAN LUYEN DECISION TREE
    # --------------------------------------

    tree = DecisionTree(
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT
    )

    tree.fit(
        X_train_scaled,
        y_train.to_numpy()
    )

    # --------------------------------------
    # 4.5. DU DOAN
    # --------------------------------------

    predictions = tree.predict(
        X_val_scaled
    )

    # --------------------------------------
    # 4.6. DANH GIA
    # --------------------------------------

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    accuracy_scores.append(accuracy)
    f1_scores.append(f1)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")


# ==========================================
# 5. TONG HOP KET QUA
# ==========================================

print("\n" + "=" * 50)
print("5-FOLD CROSS VALIDATION")
print("=" * 50)

print("\nAccuracy tung fold:")
print(np.round(accuracy_scores, 4))

print("\nF1 Score tung fold:")
print(np.round(f1_scores, 4))

print("\nAccuracy Mean:")
print(
    round(
        float(np.mean(accuracy_scores)),
        4
    )
)

print("\nAccuracy Std:")
print(
    round(
        float(np.std(accuracy_scores)),
        4
    )
)

print("\nF1 Mean:")
print(
    round(
        float(np.mean(f1_scores)),
        4
    )
)

print("\nF1 Std:")
print(
    round(
        float(np.std(f1_scores)),
        4
    )
)