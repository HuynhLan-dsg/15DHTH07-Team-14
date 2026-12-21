"""
models/baseline.py
Nguoi phu trach: Doan Duong Gia

Cac mo hinh DOI CHIEU (baseline) cho bai toan chan doan benh tim:
  1. doan_pho_bien : luon doan lop xuat hien nhieu nhat (bat buoc)
  2. cay_sklearn   : DecisionTreeClassifier(criterion="gini") tren 13 dac trung goc
  3. logistic      : LogisticRegression cua scikit-learn tren du lieu goc

Nguyen tac (theo tai lieu 07/07b):
  - Moi buoc bien doi (dien khuyet, one-hot, chuan hoa) nam TRONG Pipeline,
    nen chi duoc khop tren tap huan luyen cua tung fold -> khong ro ri.
  - Sieu tham so (do sau cay, C cua logistic) chon bang CV BEN TRONG tap huan luyen.
  - Do do chinh: accuracy (nhi phan), macro-F1 (5 muc benh).

File nay chi DINH NGHIA mo hinh. Chay thi nghiem va ghi ket qua: experiments/baseline_experiment.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:  # khi nhom co experiments/cau_hinh.py thi dung chung hat giong
    from experiments.cau_hinh import HAT_GIONG
except ImportError:
    HAT_GIONG = 20262027

# 4 cot hang muc duoc ma bang so: phai one-hot (de bai yeu cau)
COT_HANG_MUC = ["cp", "restecg", "slope", "thal"]
COT_SO = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"]

TEN_MO_HINH = ["doan_pho_bien", "cay_sklearn", "logistic"]
TEN_HIEN_THI = {
    "doan_pho_bien": "Doan lop pho bien nhat",
    "cay_sklearn": "Cay quyet dinh (sklearn, Gini)",
    "logistic": "Hoi quy logistic (sklearn)",
}


def nap_X_y(nhi_phan=True):
    """Doc du lieu goc, GIU NGUYEN o khuyet (se dien trong Pipeline, theo tung fold).

    nhi_phan=True : y = 0 (khong benh) / 1 (co benh, num > 0)
    nhi_phan=False: y = num, 5 muc 0..4
    Chay tu thu muc goc cua du an (de data/raw/... tim thay).
    """
    from data.tien_xu_ly import load_raw_data  # import tu ma goc cua Lan, khong sao chep

    df = load_raw_data().replace("?", np.nan).apply(pd.to_numeric)
    X = df.drop(columns="num")
    y = (df["num"] > 0).astype(int) if nhi_phan else df["num"].astype(int)
    return X, y.to_numpy()


def tao_tien_xu_ly(one_hot=True):
    """Dien khuyet + (one-hot 4 cot hang muc) + chuan hoa cot so."""
    so = Pipeline([("dien", SimpleImputer(strategy="median")),
                   ("chuan", StandardScaler())])
    if not one_hot:
        return ColumnTransformer([("so", so, COT_SO + COT_HANG_MUC)], sparse_threshold=0)
    hang_muc = Pipeline([("dien", SimpleImputer(strategy="most_frequent")),
                         ("ma", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("so", so, COT_SO), ("hm", hang_muc, COT_HANG_MUC)],
                             sparse_threshold=0)


def tao_mo_hinh(ten, one_hot=True, hat_giong=HAT_GIONG):
    """Tra ve (pipeline, luoi_tham_so). Luoi rong = khong can tinh chinh."""
    tx = tao_tien_xu_ly(one_hot)
    if ten == "doan_pho_bien":
        return Pipeline([("tx", tx), ("mh", DummyClassifier(strategy="most_frequent"))]), {}
    if ten == "cay_sklearn":
        mh = DecisionTreeClassifier(criterion="gini", random_state=hat_giong)
        luoi = {"mh__max_depth": list(range(1, 13)),  # do sau 1..12 theo de bai
                "mh__min_samples_leaf": [1, 5, 10]}
        return Pipeline([("tx", tx), ("mh", mh)]), luoi
    if ten == "logistic":
        mh = LogisticRegression(max_iter=5000, random_state=hat_giong)
        luoi = {"mh__C": list(np.logspace(-3, 2, 11))}
        return Pipeline([("tx", tx), ("mh", mh)]), luoi
    raise ValueError(f"Khong biet mo hinh: {ten}")


def tao_bo_tinh_chinh(ten, nhi_phan=True, one_hot=True, hat_giong=HAT_GIONG):
    """Mo hinh da gan san viec chon sieu tham so bang CV 5 phan BEN TRONG tap huan luyen.

    Dung nhu mot estimator binh thuong: .fit(X_tr, y_tr) roi .predict(X_te).
    Tap kiem tra khong bao gio tham gia viec chon tham so.
    """
    pipe, luoi = tao_mo_hinh(ten, one_hot, hat_giong)
    if not luoi:
        return pipe
    cv_trong = StratifiedKFold(n_splits=5, shuffle=True, random_state=hat_giong)
    do_do = "accuracy" if nhi_phan else "f1_macro"
    return GridSearchCV(pipe, luoi, cv=cv_trong, scoring=do_do, n_jobs=1)
