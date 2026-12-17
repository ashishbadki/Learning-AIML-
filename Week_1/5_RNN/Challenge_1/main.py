import numpy as np

#Reproducible random weights
np.random.seed(42)

input_size = 1
hidden_size = 3

#RNN weights

Wx = np.random.randn(hidden_size, input_size)
Wh = np.random.randn(hidden_size, hidden_size)
bh = np.zeros((hidden_size, 1))
h = np.zeros((hidden_size, 1))

# Sequential input data
sequence = [1, 2, 3, 4, 5]

print("RNN Sequential Processing\n")

for t, value in enumerate(sequence):

    # Current input
    x = np.array([[value]])

    # Update hidden state
    h = np.tanh(
        Wx @ x + Wh @ h + bh
    )

    print(f"Time step: {t + 1}")
    print(f"Input: {value}")
    print("Hidden State:")
    print(h)
    print("-" * 30)
