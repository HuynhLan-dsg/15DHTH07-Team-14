"""
DA03 - TRAI TIM KE CHUYEN

Thi nghiem Decision Tree tren Heart Disease Dataset.

Chuc nang:
- Huan luyen Decision Tree tu viet
- Danh gia Accuracy
- Danh gia F1 Weighted
- Hien thi Confusion Matrix
- Giai thich duong di qua cay

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- Test chi duoc transform
"""

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. LAY DU LIEU
# ==========================================

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    feature_names
) = prepare_data(return_preprocessor=True)


# ==========================================
# 2. TAO DECISION TREE
# ==========================================

tree = DecisionTree(
    max_depth=6,
    min_samples_split=2
)


# ==========================================
# 3. HUAN LUYEN
# ==========================================

tree.fit(
    X_train,
    y_train.to_numpy()
)


# ==========================================
# 4. DU DOAN
# ==========================================

predictions = tree.predict(X_test)


# ==========================================
# 5. DANH GIA
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2, 3, 4]
)


# ==========================================
# 6. HIEN THI KET QUA
# ==========================================

print("=" * 50)
print("DECISION TREE EXPERIMENT")
print("=" * 50)

print("\nMax Depth:", tree.max_depth)

print("\nAccuracy:")
print(round(float(accuracy), 4))

print("\nF1 Weighted:")
print(round(float(f1), 4))

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 7. GIAI THICH DU DOAN
# ==========================================

# Lay benh nhan dau tien trong tap Test
sample = X_test[0]

# Giai thich duong di qua cay
explanation = tree.explain_prediction(
    sample,
    feature_names
)

print("\n" + "=" * 50)
print("GIAI THICH DU DOAN")
print("=" * 50)

print(
    "Nhan thuc te:",
    int(y_test.iloc[0])
)

print(
    "Nhan du doan:",
    explanation["prediction"]
)

print("\nDuong di qua cay:")

for rule in explanation["rules"]:
    print(rule)


# ==========================================
# 8. KIEM TRA KET QUA
# ==========================================

assert int(predictions[0]) == explanation["prediction"]

print("\nKiem tra predict va explain: OK")