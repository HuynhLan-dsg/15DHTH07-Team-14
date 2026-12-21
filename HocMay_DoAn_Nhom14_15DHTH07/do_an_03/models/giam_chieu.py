# Thuat toan PCA tu viet bang tay

#tao class PCA
import numpy as np
class PCA:

    def __init__(self, n_components):
        self.n_components = n_components

    # tao fit(): co nhiem vu hoc du lieu va tim cac truc  PCA
    def fit(self, X):
        #tinh trung binh 
        self.mean = np.mean(X, axis =0)
        # ==> ket qua tra ra la 13 gia tri trung binh 

        #center du lieu
        X_centered = X - self.mean

        # su dung SVD
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        total_variance = np.sum(S**2)

        #ham giup chon k
        # tinh explained_variance_ratio
        variance_ratio = S**2 / total_variance
        self.explained_variance_ratio = (
            variance_ratio[:self.n_components]
        )
        #chon components
        self.components = Vt[:self.n_components]

    def get_variance_ratio(self):
     return self.explained_variance_ratio

    def cumulative_variance(self):
     return np.cumsum(
        self.explained_variance_ratio
     )

    
    # tao transform(): chieu du lieu len cac truc PCA

    def transform(self, X):
        X_centered = X- self.mean

        #X_center.shape = (242, 13) x self.components.T.shape = (13, 5) => ket qua tra ra ka (242, 5)
        return np.dot(X_centered, self.components.T)

    #Fit transform: goi 2 ham lien tiep
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    