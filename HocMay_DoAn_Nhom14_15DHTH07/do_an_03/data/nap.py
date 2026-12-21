import pandas as pd

columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num"
]

df = pd.read_csv(
    "data/raw/processed.cleveland.data",
    names=columns
)

print("=" * 50)
print("KICH THUOC DU LIEU")
print(df.shape)

print("=" * 50)
print("THONG TIN CAC COT")
print(df.info())

print("=" * 50)
print("DEM DAU ?")
print((df == "?").sum())

print("=" * 50)
print("PHAN BO NHAN")
print(df["num"].value_counts())