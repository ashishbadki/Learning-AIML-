import numpy as np

data = np.array([10, 20, 30, 40, 50])

print("Mean:", np.mean(data))
print("Population Variance:", np.var(data))
print("Population Standard Deviation:", np.std(data))

print("Sample Variance:", np.var(data, ddof=1))
print("Sample Standard Deviation:", np.std(data, ddof=1))