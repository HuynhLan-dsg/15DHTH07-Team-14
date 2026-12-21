#Thu co khop giua code minh viet voi skitlearn ko


from data.tien_xu_ly import prepare_data

from models.giam_chieu import PCA

from sklearn.decomposition import PCA as SklearnPCA

import numpy as np


X_train, X_test, y_train, y_test = prepare_data()

k = 5


# PCA tu viet
my_pca = PCA(k)

X_my = my_pca.fit_transform(X_train)


# PCA sklearn
sk_pca = SklearnPCA(
    n_components=k
)

X_sk = sk_pca.fit_transform(X_train)


print("Shape PCA tu viet:")
print(X_my.shape)

print("\nShape PCA sklearn:")
print(X_sk.shape)

#kiem tra Variance
print("\nVariance Ratio tu viet:")
print(
    my_pca.get_variance_ratio()
)

print("\nVariance Ratio sklearn:")
print(
    sk_pca.explained_variance_ratio_
)

#So sanh bang sai so
diff = np.abs(
    my_pca.get_variance_ratio()
    -
    sk_pca.explained_variance_ratio_
)

print("\nSai so:")

print(diff)

#tinh trung binh
print(
    "\nSai so trung binh:"
)

print(
    np.mean(diff)
)
