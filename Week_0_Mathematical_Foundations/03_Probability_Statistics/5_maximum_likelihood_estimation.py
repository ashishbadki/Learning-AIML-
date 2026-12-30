import numpy as np

data = np.array([
    1, 1, 0, 1, 1,
    1, 0, 1, 1, 1
])

successes = np.sum(data)

total_trials = len(data)

p_mle = successes / total_trials

print("MLE estimate:", p_mle)