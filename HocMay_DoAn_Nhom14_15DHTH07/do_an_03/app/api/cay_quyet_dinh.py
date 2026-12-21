"""
DA03 - Trai Tim Ke Chuyen

API xuat cau truc hai cay Decision Tree.

1. Decision Tree khong PCA
2. Decision Tree sau PCA

Tranh Data Leakage:
- Preprocessor chi fit tren Train
- StandardScaler chi fit tren Train
- PCA chi fit tren Train
- Khong su dung Test de huan luyen
"""

from fastapi import APIRouter

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree
from models.giam_chieu import PCA


# ==========================================
# 1. KHOI TAO ROUTER
# ==========================================

router = APIRouter()


# ==========================================
# 2. CHUYEN NODE THANH DICTIONARY
# ==========================================

def node_to_dict(node, feature_names):
    """
    Chuyen cau truc Node cua Decision Tree
    thanh dictionary de FastAPI tra JSON.
    """

    # Neu la node la
    if node.value is not None:
        return {
            "type": "leaf",
            "prediction": int(node.value)
        }

    # Neu la node quyet dinh
    feature_index = int(node.feature)

    return {
        "type": "decision",

        "feature": feature_names[feature_index],

        "threshold": round(
            float(node.threshold),
            4
        ),

        "left": node_to_dict(
            node.left,
            feature_names
        ),

        "right": node_to_dict(
            node.right,
            feature_names
        )
    }


# ==========================================
# 3. API XUAT HAI CAY
# ==========================================

@router.get("/hai-cay")
def get_two_trees():
    """
    Tra ve cau truc hai cay:

    original: Decision Tree khong PCA
    pca: Decision Tree sau PCA
    """

    # --------------------------------------
    # BUOC 1: LAY DU LIEU
    # --------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        feature_names
    ) = prepare_data(
        return_preprocessor=True
    )

    # Lay nhan huan luyen
    y_train_array = y_train.to_numpy()

    # --------------------------------------
    # BUOC 2: CAY KHONG PCA
    # --------------------------------------

    tree_original = DecisionTree(
        max_depth=6,
        min_samples_split=2
    )

    tree_original.fit(
        X_train,
        y_train_array
    )

    original_structure = node_to_dict(
        tree_original.root,
        feature_names
    )

    # --------------------------------------
    # BUOC 3: GIAM CHIEU BANG PCA
    # --------------------------------------

    n_components = 16

    pca = PCA(
        n_components=n_components
    )

    # PCA chi fit tren tap Train
    X_train_pca = pca.fit_transform(
        X_train
    )

    # Khong can transform X_test vi API nay
    # chi xuat cau truc cay da huan luyen

    # --------------------------------------
    # BUOC 4: CAY SAU PCA
    # --------------------------------------

    tree_pca = DecisionTree(
        max_depth=6,
        min_samples_split=2
    )

    tree_pca.fit(
        X_train_pca,
        y_train_array
    )

    # Ten cac thanh phan chinh
    pca_feature_names = [
        f"PC{i + 1}"
        for i in range(n_components)
    ]

    pca_structure = node_to_dict(
        tree_pca.root,
        pca_feature_names
    )

    # --------------------------------------
    # BUOC 5: TRA KET QUA JSON
    # --------------------------------------

    return {
        "original": original_structure,
        "pca": pca_structure
    }