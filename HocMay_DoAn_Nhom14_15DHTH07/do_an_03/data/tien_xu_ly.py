"""DA03 - Heart Disease preprocessing.

Training/validation/test preprocessing is fitted only on training data.
load_processed_data() is for EDA/export, NOT model evaluation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]
NUMERIC_COLUMNS = [
    "age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"
]
CATEGORICAL_COLUMNS = ["cp", "restecg", "slope", "thal"]
RAW_PATH = Path(__file__).resolve().parent / "raw" / "processed.cleveland.data"
PROCESSED_PATH = Path(__file__).resolve().parent / "processed" / "heart_processed.csv"


def load_raw_data():
    """Read the unmodified Cleveland dataset."""
    return pd.read_csv(RAW_PATH, names=COLUMNS)


def load_clean_data():
    """Convert missing markers and numeric types; do not fit statistics."""
    return load_raw_data().replace("?", np.nan).apply(pd.to_numeric)


def create_preprocessor():
    """Return a NEW unfitted preprocessor for each train split/fold."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_COLUMNS),
         ("cat", categorical, CATEGORICAL_COLUMNS)],
        remainder="drop", verbose_feature_names_out=False,
        sparse_threshold=0
    )


def prepare_data(return_preprocessor=False):
    """Return train/test arrays and labels; optionally scaler and feature names.

    The fitted encoder is accessible via scaler.preprocessor_ for legacy API
    compatibility. For a new patient: scaler.transform(scaler.preprocessor_.transform(df)).
    """
    df = load_clean_data()
    X = df.drop(columns="num")
    y = df["num"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    preprocessor = create_preprocessor()
    train_encoded = preprocessor.fit_transform(X_train)
    test_encoded = preprocessor.transform(X_test)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_encoded)
    test_scaled = scaler.transform(test_encoded)
    feature_names = preprocessor.get_feature_names_out().tolist()
    scaler.preprocessor_ = preprocessor
    if not np.isfinite(train_scaled).all() or not np.isfinite(test_scaled).all():
        raise ValueError("Non-finite values found after preprocessing")
    if return_preprocessor:
        return train_scaled, test_scaled, y_train, y_test, scaler, feature_names
    return train_scaled, test_scaled, y_train, y_test


def load_processed_data():
    """Whole-dataset transformation for EDA/export only; NEVER train on this."""
    df = load_clean_data()
    preprocessor = create_preprocessor()
    encoded = preprocessor.fit_transform(df.drop(columns="num"))
    result = pd.DataFrame(
        encoded, columns=preprocessor.get_feature_names_out(), index=df.index
    )
    result["num"] = df["num"].astype(int)
    return result


def save_processed_data():
    """Save EDA-oriented CSV; not a training dataset."""
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    load_processed_data().to_csv(PROCESSED_PATH, index=False)
    print(f"Da luu file EDA: {PROCESSED_PATH}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, names = prepare_data(True)
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
    print("So dac trung:", len(names))
    print("So gia tri khong hop le:",
          int((~np.isfinite(X_train)).sum() + (~np.isfinite(X_test)).sum()))
    print("Trung binh cot dau train:", round(float(X_train[:, 0].mean()), 5))
    print("Do lech chuan cot dau train:", round(float(X_train[:, 0].std()), 5))
    print("Luu y: CSV processed chi dung cho EDA, khong dung huan luyen.")
