"""
DA03 - Trai Tim Ke Chuyen

So sanh:
1. Decision Tree tu viet
2. PCA + Decision Tree tu viet

Cau hinh duoc chon bang Cross Validation tren Train.

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- PCA chi fit tren Train
- Test chi duoc transform
"""

from pathlib import Path

import pandas as pd

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree
from models.giam_chieu import PCA

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. CAU HINH DA CHON BANG CV
# ==========================================

DT_MAX_DEPTH = 6

PCA_MAX_DEPTH = 6
PCA_N_COMPONENTS = 16

MIN_SAMPLES_SPLIT = 2

LABELS = [0, 1, 2, 3, 4]


# ==========================================
# 2. LAY DU LIEU
# ==========================================

X_train, X_test, y_train, y_test = prepare_data()

print("=" * 55)
print("SO SANH DECISION TREE VA PCA + DECISION TREE")
print("=" * 55)

print("\nSo mau Train:", len(X_train))
print("So mau Test:", len(X_test))
print("So dac trung:", X_train.shape[1])


# ==========================================
# 3. MODEL 1: DECISION TREE
# ==========================================

tree = DecisionTree(
    max_depth=DT_MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT
)

tree.fit(
    X_train,
    y_train.to_numpy()
)

pred_tree = tree.predict(X_test)

acc_tree = accuracy_score(
    y_test,
    pred_tree
)

f1_tree = f1_score(
    y_test,
    pred_tree,
    average="weighted",
    zero_division=0
)

cm_tree = confusion_matrix(
    y_test,
    pred_tree,
    labels=LABELS
)


# ==========================================
# 4. MODEL 2: PCA + DECISION TREE
# ==========================================

pca = PCA(
    n_components=PCA_N_COMPONENTS
)

# PCA chi fit tren Train
X_train_pca = pca.fit_transform(X_train)

# Test chi duoc transform
X_test_pca = pca.transform(X_test)

tree_pca = DecisionTree(
    max_depth=PCA_MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT
)

tree_pca.fit(
    X_train_pca,
    y_train.to_numpy()
)

pred_tree_pca = tree_pca.predict(X_test_pca)

acc_tree_pca = accuracy_score(
    y_test,
    pred_tree_pca
)

f1_tree_pca = f1_score(
    y_test,
    pred_tree_pca,
    average="weighted",
    zero_division=0
)

cm_tree_pca = confusion_matrix(
    y_test,
    pred_tree_pca,
    labels=LABELS
)


# ==========================================
# 5. IN KET QUA
# ==========================================

print("\n" + "=" * 55)
print("MODEL 1: DECISION TREE")
print("=" * 55)

print("Max Depth:", DT_MAX_DEPTH)
print("Accuracy:", round(acc_tree, 4))
print("F1 Weighted:", round(f1_tree, 4))

print("\nConfusion Matrix:")
print(cm_tree)


print("\n" + "=" * 55)
print("MODEL 2: PCA + DECISION TREE")
print("=" * 55)

print("Max Depth:", PCA_MAX_DEPTH)
print("PCA Components:", PCA_N_COMPONENTS)

print("Accuracy:", round(acc_tree_pca, 4))
print("F1 Weighted:", round(f1_tree_pca, 4))

print("\nConfusion Matrix:")
print(cm_tree_pca)


# ==========================================
# 6. TINH CHENH LECH
# ==========================================

accuracy_diff = acc_tree_pca - acc_tree
f1_diff = f1_tree_pca - f1_tree

print("\n" + "=" * 55)
print("CHENH LECH PCA + DT SO VOI DT")
print("=" * 55)

print(
    "Accuracy:",
    round(accuracy_diff * 100, 2),
    "diem phan tram"
)

print(
    "F1 Weighted:",
    round(f1_diff * 100, 2),
    "diem phan tram"
)


# ==========================================
# 7. XUAT KET QUA CSV
# ==========================================

results = pd.DataFrame([
    {
        "model": "Decision Tree",
        "max_depth": DT_MAX_DEPTH,
        "n_components": None,
        "accuracy": acc_tree,
        "f1_weighted": f1_tree
    },
    {
        "model": "PCA + Decision Tree",
        "max_depth": PCA_MAX_DEPTH,
        "n_components": PCA_N_COMPONENTS,
        "accuracy": acc_tree_pca,
        "f1_weighted": f1_tree_pca
    }
])

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "final_model_comparison.csv"

results.to_csv(
    output_file,
    index=False
)

print("\nDa luu ket qua tai:")
print(output_file)