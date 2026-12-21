"""Kiem thu chung minh tien xu ly DA-03 khong ro ri du lieu tu tap kiem tra."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data.tien_xu_ly import (
    create_preprocessor,
    load_clean_data,
    prepare_data,
)

HAT_GIONG = 42


def _tach_raw():
    df = load_clean_data()
    X = df.drop(columns="num")
    y = df["num"].astype(int)
    return train_test_split(
        X, y, test_size=0.2, random_state=HAT_GIONG, stratify=y
    )


def _fit_transform_split(X_tr, X_te):
    preprocessor = create_preprocessor()
    tr_encoded = preprocessor.fit_transform(X_tr)
    te_encoded = preprocessor.transform(X_te)

    scaler = StandardScaler()
    tr_scaled = scaler.fit_transform(tr_encoded)
    te_scaled = scaler.transform(te_encoded)

    names = preprocessor.get_feature_names_out().tolist()
    scaler.preprocessor_ = preprocessor
    return tr_scaled, te_scaled, scaler, names


def test_khong_ro_ri_khi_bien_doi_x_test():
    X_tr, X_te, _, _ = _tach_raw()

    X_te_lech = X_te.copy()
    # Day gia tri cot so len cuc lon va chen muc hang muc la vao tap kiem tra
    X_te_lech["chol"] = X_te_lech["chol"] * 100.0 + 9999.0
    X_te_lech["thalach"] = -500.0
    X_te_lech["cp"] = 99
    X_te_lech["ca"] = np.nan

    tr_goc, _, scaler_goc, names_goc = _fit_transform_split(X_tr, X_te)
    tr_lech, te_lech, scaler_lech, names_lech = _fit_transform_split(X_tr, X_te_lech)

    assert names_goc == names_lech
    assert np.allclose(tr_goc, tr_lech, atol=1e-12)
    assert np.isfinite(te_lech).all()

    # Thong ke imputer khop tren X_train phai giu nguyen
    num_goc = scaler_goc.preprocessor_.named_transformers_["num"]
    num_lech = scaler_lech.preprocessor_.named_transformers_["num"]
    assert np.allclose(
        num_goc.named_steps["imputer"].statistics_,
        num_lech.named_steps["imputer"].statistics_,
    )

    # Thong ke StandardScaler khop tren train_encoded phai giu nguyen
    assert np.allclose(scaler_goc.mean_, scaler_lech.mean_)
    assert np.allclose(scaler_goc.scale_, scaler_lech.scale_)


def test_prepare_data_tuong_thich_api():
    X_tr, X_te, _, _, scaler, names = prepare_data(return_preprocessor=True)
    assert X_tr.shape[1] == len(names)
    assert X_te.shape[1] == len(names)
    assert hasattr(scaler, "preprocessor_")