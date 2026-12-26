
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import mutual_info_score


# ==========================================
# 1. ENTROPY
# ==========================================

def calculate_entropy(probabilities):

    probabilities = np.array(probabilities, dtype=float)

    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log2(probabilities))


print("\n--- ENTROPY ---")

print("Fair coin:",
      calculate_entropy([0.5, 0.5]))

print("Biased coin:",
      calculate_entropy([0.9, 0.1]))


# ==========================================
# 2. CROSS ENTROPY
# ==========================================

def calculate_cross_entropy(p, q):

    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)

    return -np.sum(p * np.log(q))


print("\n--- CROSS ENTROPY ---")

actual = [0.7, 0.3]
predicted = [0.5, 0.5]

print("Cross Entropy:",
      calculate_cross_entropy(actual, predicted))


# ==========================================
# 3. KL DIVERGENCE
# ==========================================

def calculate_kl(p, q):

    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)

    mask = p > 0

    if np.any(q[mask] == 0):
        return float("inf")

    return np.sum(
        p[mask] * np.log(p[mask] / q[mask])
    )


print("\n--- KL DIVERGENCE ---")

print("KL:",
      calculate_kl([0.7, 0.3], [0.5, 0.5]))


# ==========================================
# 4. MUTUAL INFORMATION
# ==========================================

print("\n--- MUTUAL INFORMATION ---")

x = [0, 0, 1, 1, 0, 1]
y = [0, 0, 1, 1, 0, 1]

mi = mutual_info_score(x, y)

print("Mutual Information:", mi)


# ==========================================
# 5. INFORMATION GAIN
# ==========================================

print("\n--- INFORMATION GAIN ---")

parent_entropy = calculate_entropy([0.5, 0.5])

left_entropy = calculate_entropy([1.0, 0.0])

right_entropy = calculate_entropy([0.0, 1.0])

weighted_entropy = (
    0.5 * left_entropy +
    0.5 * right_entropy
)

information_gain = parent_entropy - weighted_entropy

print("Information Gain:", information_gain)


# ==========================================
# 6. PYTORCH CROSS ENTROPY
# ==========================================

print("\n--- PYTORCH CROSS ENTROPY ---")

logits = torch.tensor([[2.0, 0.5]])

target = torch.tensor([0])

loss = F.cross_entropy(logits, target)

print("Neural Network Loss:", loss.item())


# ==========================================
# 7. PERPLEXITY
# ==========================================

print("\n--- PERPLEXITY ---")

cross_entropy = 2.0

perplexity = np.exp(cross_entropy)

print("Perplexity:", perplexity)
