"""
DA03 - TRAI TIM KE CHUYEN

THI NGHIEM PCA TU VIET BANG NUMPY

Chuc nang:
1. Lay du lieu da tien xu ly
2. Tranh Data Leakage
3. Thu PCA voi k tu 2 den so dac trung
4. Tinh phuong sai tich luy
5. Tim Best K theo nguong 95%
6. Ve bieu do phuong sai tich luy
7. Luu ket qua vao results/

Luu y:
- PCA chi fit tren Train
- Khong su dung Test de chon k
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Khong mo cua so bieu do khi chay tu dong
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from data.tien_xu_ly import prepare_data
from models.giam_chieu import PCA


# ==========================================
# 1. CAU HINH THI NGHIEM
# ==========================================

VARIANCE_THRESHOLD = 0.95

OUTPUT_DIR = Path("results")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. LAY DU LIEU
# ==========================================

X_train, X_test, y_train, y_test = prepare_data()

num_features = X_train.shape[1]

print("=" * 55)
print("THI NGHIEM PCA - DA03")
print("=" * 55)

print("\nSo mau Train:", X_train.shape[0])
print("So mau Test:", X_test.shape[0])
print("So dac trung sau One-Hot:", num_features)


# ==========================================
# 3. DANH SACH SO THANH PHAN PCA
# ==========================================

k_values = list(
    range(2, num_features + 1)
)

variance = []


# ==========================================
# 4. TINH PHUONG SAI TICH LUY
# ==========================================

print("\n===== PHUONG SAI TICH LUY =====")

for k in k_values:

    # Tao PCA tu viet
    pca = PCA(
        n_components=k
    )

    # Chi fit PCA tren Train
    pca.fit(X_train)

    # Lay phuong sai tich luy
    cumulative = float(
        pca.cumulative_variance()[-1]
    )

    variance.append(cumulative)

    print(
        f"k={k:2d}: {cumulative * 100:.2f}%"
    )


# ==========================================
# 5. TIM BEST K THEO NGUONG 95%
# ==========================================

best_k = None
best_variance = None

for k, v in zip(k_values, variance):

    if v >= VARIANCE_THRESHOLD:

        best_k = k
        best_variance = v

        break


print("\n" + "=" * 55)
print("KET QUA LUA CHON SO THANH PHAN")
print("=" * 55)

if best_k is not None:

    print("Best K:", best_k)

    print(
        "Phuong sai giu lai:",
        f"{best_variance * 100:.2f}%"
    )

else:

    print(
        "Khong co gia tri k nao dat "
        "nguong 95% phuong sai."
    )


# ==========================================
# 6. LUU KET QUA CSV
# ==========================================

results_df = pd.DataFrame({
    "k": k_values,
    "cumulative_variance": variance,
    "cumulative_variance_percent": [
        v * 100 for v in variance
    ]
})

csv_path = (
    OUTPUT_DIR / "pca_variance_results.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)

print("\nDa luu CSV:", csv_path)


# ==========================================
# 7. VE BIEU DO PCA
# ==========================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    k_values,
    np.array(variance) * 100,
    marker="o",
    color="#0b5cad",
    linewidth=2,
    markersize=5,
    label="Cumulative Variance"
)

# Duong nguong 95%
plt.axhline(
    y=VARIANCE_THRESHOLD * 100,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label="95% Variance Threshold"
)

# Danh dau Best K
if best_k is not None:

    plt.scatter(
        best_k,
        best_variance * 100,
        color="green",
        s=100,
        zorder=5,
        label=f"Best K = {best_k}"
    )

    plt.annotate(
        f"k={best_k}\n{best_variance * 100:.2f}%",
        xy=(
            best_k,
            best_variance * 100
        ),
        xytext=(10, -35),
        textcoords="offset points",
        fontsize=10
    )


# ==========================================
# 8. DINH DANG BIEU DO
# ==========================================

plt.xlabel(
    "Number of Principal Components (k)"
)

plt.ylabel(
    "Cumulative Explained Variance (%)"
)

plt.title(
    "PCA Cumulative Explained Variance - DA03"
)

plt.xticks(k_values)

plt.ylim(0, 105)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()


# ==========================================
# 9. LUU BIEU DO
# ==========================================

image_path = (
    OUTPUT_DIR / "pca_cumulative_variance.png"
)

plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight"
)

# Dong bieu do de khong chan chuong trinh
plt.close()

print("Da luu bieu do:", image_path)


# ==========================================
# 10. KIEM TRA KET QUA
# ==========================================

print("\n" + "=" * 55)
print("KIEM TRA PCA")
print("=" * 55)

# Phuong sai tich luy phai khong giam
is_increasing = np.all(
    np.diff(variance) >= -1e-10
)

print(
    "Phuong sai tich luy khong giam:",
    bool(is_increasing)
)

print(
    "Phuong sai tai k lon nhat:",
    f"{variance[-1] * 100:.2f}%"
)

print("\nHOAN THANH THI NGHIEM PCA!")
