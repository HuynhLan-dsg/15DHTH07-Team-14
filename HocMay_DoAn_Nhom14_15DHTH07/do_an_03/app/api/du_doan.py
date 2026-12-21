"""
DA03 - Trai Tim Ke Chuyen

API du doan benh tim
Su dung Decision Tree tu viet bang NumPy.

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- Benh nhan moi chi duoc transform
"""

import pandas as pd

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree


# ==========================================
# 1. KHOI TAO ROUTER
# ==========================================

router = APIRouter()


# ==========================================
# 2. LAY DU LIEU VA PREPROCESSOR
# ==========================================

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    feature_names
) = prepare_data(return_preprocessor=True)


# Lay bo tien xu ly da fit tren Train
preprocessor = scaler.preprocessor_


# ==========================================
# 3. HUAN LUYEN DECISION TREE
# ==========================================

tree = DecisionTree(
    max_depth=6,
    min_samples_split=2
)

tree.fit(
    X_train,
    y_train.to_numpy()
)


# ==========================================
# 4. SCHEMA DU LIEU BENH NHAN
# ==========================================

class HeartInput(BaseModel):

    age: int = Field(ge=1, le=120)

    sex: Literal[0, 1]

    cp: Literal[1, 2, 3, 4]

    trestbps: float = Field(gt=0)

    chol: float = Field(ge=0)

    fbs: Literal[0, 1]

    restecg: Literal[0, 1, 2]

    thalach: float = Field(gt=0)

    exang: Literal[0, 1]

    oldpeak: float = Field(ge=0)

    slope: Literal[1, 2, 3]

    ca: Literal[0, 1, 2, 3]

    thal: Literal[3, 6, 7]


# ==========================================
# 5. HAM TIEN XU LY BENH NHAN MOI
# ==========================================

def preprocess_patient(data: HeartInput):

    # Chuyen du lieu thanh DataFrame
    df = pd.DataFrame([
        data.model_dump()
    ])

    # Su dung preprocessor da fit tren Train
    X_processed = preprocessor.transform(df)

    # Chuan hoa bang scaler da fit tren Train
    X_scaled = scaler.transform(X_processed)

    return X_scaled


# ==========================================
# 6. API DU DOAN
# ==========================================

@router.post("/predict")
def predict(data: HeartInput):

    # Buoc 1: Tien xu ly benh nhan
    X_new = preprocess_patient(data)

    # Buoc 2: Du doan
    result = tree.predict(X_new)

    prediction = int(result[0])

    # Buoc 3: Giai thich duong di qua cay
    explanation = tree.explain_prediction(
        X_new[0],
        feature_names
    )

    # Kiem tra hai ket qua co khop nhau
    if prediction != explanation["prediction"]:
        raise RuntimeError(
            "Ket qua du doan va giai thich khong khop"
        )

    # Buoc 4: Tao thong bao
    if prediction == 0:
        message = (
            "Mo hinh du doan khong co benh tim "
            "theo nhan du lieu."
        )
    else:
        message = (
            f"Mo hinh du doan co benh tim "
            f"(nhan phan loai {prediction})."
        )

    # Buoc 5: Tra JSON
    return {
        "prediction": prediction,
        "has_disease": prediction != 0,
        "message": message,
        "rules": explanation["rules"],
        "model": "Decision Tree tu viet",
        "num_features": len(feature_names),
        "disclaimer": (
            "Ket qua chi phuc vu hoc tap va nghien cuu, "
            "khong thay the chan doan y khoa."
        )
    }