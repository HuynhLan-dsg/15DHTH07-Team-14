"""
DA03 - Trai Tim Ke Chuyen

API huan luyen Decision Tree tu viet bang NumPy.

Chuc nang:
- Dieu chinh sieu tham so Decision Tree
- Huan luyen co PCA hoac khong PCA
- Danh gia Accuracy, F1 Weighted
- Hien thi Confusion Matrix

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- PCA chi fit tren Train
- Test chi duoc transform

Luu y:
API nay phuc vu demo tuong tac.
Khong dung ket qua Test de chon sieu tham so.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree
from models.giam_chieu import PCA


# ==========================================
# 1. KHOI TAO ROUTER
# ==========================================

router = APIRouter()


# ==========================================
# 2. SCHEMA NHAN THAM SO
# ==========================================

class TrainInput(BaseModel):

    max_depth: int = Field(
        default=6,
        ge=1,
        le=20
    )

    min_samples_split: int = Field(
        default=2,
        ge=2,
        le=100
    )

    use_pca: bool = False

    n_components: int = Field(
        default=16,
        ge=1,
        le=22
    )


# ==========================================
# 3. HAM HUAN LUYEN DUNG CHUNG
# ==========================================

def run_training(config: TrainInput):
    """
    Huan luyen Decision Tree theo cau hinh.

    Du lieu Test khong tham gia fit
    preprocessor, scaler hoac PCA.
    """

    # --------------------------------------
    # BUOC 1: LAY DU LIEU
    # --------------------------------------

    X_train, X_test, y_train, y_test = prepare_data()

    original_features = X_train.shape[1]

    # --------------------------------------
    # BUOC 2: GIAM CHIEU NEU CO PCA
    # --------------------------------------

    if config.use_pca:

        if config.n_components > original_features:
            raise ValueError(
                "So thanh phan PCA vuot qua so dac trung."
            )

        pca = PCA(
            n_components=config.n_components
        )

        # Chi fit PCA tren Train
        X_train = pca.fit_transform(X_train)

        # Test chi transform
        X_test = pca.transform(X_test)

    # --------------------------------------
    # BUOC 3: TAO DECISION TREE
    # --------------------------------------

    tree = DecisionTree(
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split
    )

    # --------------------------------------
    # BUOC 4: HUAN LUYEN
    # --------------------------------------

    tree.fit(
        X_train,
        y_train.to_numpy()
    )

    # --------------------------------------
    # BUOC 5: DU DOAN
    # --------------------------------------

    predictions = tree.predict(X_test)

    # --------------------------------------
    # BUOC 6: DANH GIA
    # --------------------------------------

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

    # --------------------------------------
    # BUOC 7: TRA KET QUA JSON
    # --------------------------------------

    return {
        "message": "Huan luyen thanh cong",

        "config": {
            "max_depth": config.max_depth,
            "min_samples_split": config.min_samples_split,
            "use_pca": config.use_pca,
            "n_components": (
                config.n_components
                if config.use_pca
                else None
            )
        },

        "original_features": int(original_features),

        "features_after_pca": int(X_train.shape[1]),

        "accuracy": round(float(accuracy), 4),

        "f1_score": round(float(f1), 4),

        "confusion_matrix": cm.tolist()
    }


# ==========================================
# 4. API HUAN LUYEN MAC DINH
# ==========================================

@router.get("/train")
def train_model():

    config = TrainInput(
        max_depth=6,
        min_samples_split=2,
        use_pca=False,
        n_components=16
    )

    return run_training(config)


# ==========================================
# 5. API HUAN LUYEN CO THAM SO
# ==========================================

@router.post("/train-config")
def train_with_config(config: TrainInput):

    return run_training(config)