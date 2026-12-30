
import numpy as np

# 1. VECTORS
v1 = np.array([2, 3, 4])
v2 = np.array([5, 6, 7])

print("Vector:", v1)
print("Dimension:", v1.ndim)
print("Shape:", v1.shape)

# 2. VECTOR MAGNITUDE
print("L2 Norm:", np.linalg.norm(v1))
print("L1 Norm:", np.linalg.norm(v1, ord=1))

# 3. DOT PRODUCT
print("Dot Product:", np.dot(v1, v2))

# 4. MATRICES
A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

print("Matrix A:\n", A)
print("Shape:", A.shape)

# 5. MATRIX MULTIPLICATION
print("Matrix Product:\n", A @ B)

# 6. LINEAR TRANSFORMATION
transformation = np.array([
    [2, 0],
    [0, 3]
])

point = np.array([4, 5])

print("Transformed:", transformation @ point)

# 7. ORTHOGONALITY
u = np.array([1, 0])
v = np.array([0, 1])

print("Orthogonal:", np.dot(u, v) == 0)

# 8. EIGENVALUES AND EIGENVECTORS
matrix = np.array([
    [2, 0],
    [0, 3]
])

eigenvalues, eigenvectors = np.linalg.eig(matrix)

print("Eigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)

# 9. SVD
U, S, VT = np.linalg.svd(A)

print("U:\n", U)
print("Singular Values:", S)
print("VT:\n", VT)

# Reconstruct original matrix
reconstructed = U @ np.diag(S) @ VT

print("Reconstructed:\n", reconstructed)

# 10. FROBENIUS NORM
print("Frobenius Norm:", np.linalg.norm(A, ord="fro"))

# 11. PCA
from sklearn.decomposition import PCA

data = np.array([
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9],
    [10, 11]
])

pca = PCA(n_components=1)

reduced_data = pca.fit_transform(data)

print("Reduced Data:\n", reduced_data)

print(
    "Explained Variance:",
    pca.explained_variance_ratio_
)
