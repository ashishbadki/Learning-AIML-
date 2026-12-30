import numpy as np

hours_studied = np.array([1, 2, 3, 4, 5])
marks = np.array([20, 35, 50, 65, 80])

covariance = np.cov(hours_studied, marks)

correlation = np.corrcoef(hours_studied, marks)

print("Covariance:")
print(covariance)

print("Correlation:")
print(correlation)