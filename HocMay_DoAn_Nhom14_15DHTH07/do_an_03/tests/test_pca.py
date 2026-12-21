import numpy as np

from models.giam_chieu import PCA

X = np.random.rand(100,13)

pca = PCA(5)

X_new = pca.fit_transform(X)

print("Shape cu:")
print(X.shape)

print("\nShape moi:")
print(X_new.shape)

#cho biet % thong tin duoc giu lai
print("\nVariance Ratio:")
print(
    pca.get_variance_ratio()
)

# tong % thong tin duoc giu lai
print("\nCumulative Variance:")
print(
    pca.cumulative_variance()
)
