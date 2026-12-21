"""
DA03 - Trai Tim Ke Chuyen

API phan tich PCA tu viet bang NumPy.

Chuc nang:
1. Tim Best K theo nguong 95% phuong sai
2. Lay phuong sai tich luy theo k
3. Tranh Data Leakage

Luu y:
- PCA chi fit tren Train
- Khong su dung Test de tinh PCA
- Best K theo variance khac Best K theo F1
"""

from fastapi import APIRouter, HTTPException

from data.tien_xu_ly import prepare_data
from models.giam_chieu import PCA


# ==========================================
# 1. KHOI TAO ROUTER
# ==========================================

router = APIRouter()


# ==========================================
# 2. LAY DU LIEU TRAIN
# ==========================================

X_train, X_test, y_train, y_test = prepare_data()

NUM_FEATURES = X_train.shape[1]

VARIANCE_THRESHOLD = 0.95


# ==========================================
# 3. TINH PHUONG SAI TICH LUY
# ==========================================

def calculate_variances():
    """
    Tinh phuong sai tich luy tu k=2
    den so dac trung sau One-Hot.

    PCA chi fit tren tap Train.
    """

    variances = []

    for k in range(2, NUM_FEATURES + 1):

        pca = PCA(
            n_components=k
        )

        # Chi fit tren Train
        pca.fit(X_train)

        cumulative = float(
            pca.cumulative_variance()[-1]
        )

        variances.append(cumulative)

    return variances


# Tinh mot lan khi khoi tao API
VARIANCES = calculate_variances()


# ==========================================
# 4. API BEST K THEO PHUONG SAI
# ==========================================

@router.get("/best-k")
def best_k():
    """
    Tim k nho nhat giu it nhat 95% phuong sai.
    """

    for k, variance in enumerate(
        VARIANCES,
        start=2
    ):

        if variance >= VARIANCE_THRESHOLD:

            return {
                "best_k": k,
                "variance": round(
                    variance * 100,
                    2
                )
            }

    return {
        "message": (
            "Khong tim thay k dat nguong "
            "95% phuong sai."
        )
    }


# ==========================================
# 5. API PHUONG SAI THEO K
# ==========================================

@router.get("/k/{k}")
def test_k(k: int):
    """
    Tra ve phuong sai tich luy ung voi k.
    """

    if k < 2 or k > NUM_FEATURES:

        raise HTTPException(
            status_code=422,
            detail=(
                f"k phai nam trong khoang "
                f"2 den {NUM_FEATURES}"
            )
        )

    variance = VARIANCES[k - 2]

    return {
        "k": k,
        "variance": round(
            variance * 100,
            2
        )
    }