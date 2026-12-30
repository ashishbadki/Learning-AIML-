import numpy as np
from scipy import stats

data = np.array([
    35, 40, 42, 38, 45,
    43, 39, 41, 44, 37
])

mean = np.mean(data)

confidence = 0.95

interval = stats.t.interval(
    confidence,
    df=len(data) - 1,
    loc=mean,
    scale=stats.sem(data)
)

print("Sample Mean:", mean)
print("95% Confidence Interval:", interval)