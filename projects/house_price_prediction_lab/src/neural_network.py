import numpy as np


class NeuralNetwork:

    def __init__(
        self,
        input_size=8,
        hidden1=64,
        hidden2=32,
        learning_rate=0.001,
        epochs=200,
        batch_size=64,
        seed=42
    ):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

        rng = np.random.default_rng(seed)

        # He initialization
        self.W1 = rng.normal(
            0,
            np.sqrt(2 / input_size),
            (input_size, hidden1)
        )

        self.b1 = np.zeros((1, hidden1))

        self.W2 = rng.normal(
            0,
            np.sqrt(2 / hidden1),
            (hidden1, hidden2)
        )

        self.b2 = np.zeros((1, hidden2))

        self.W3 = rng.normal(
            0,
            np.sqrt(1 / hidden2),
            (hidden2, 1)
        )

        self.b3 = np.zeros((1, 1))

        self.loss_history = []

    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_derivative(self, Z):
        return (Z > 0).astype(float)

    def forward(self, X):

        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3

        return self.Z3

    def calculate_loss(self, y_true, y_pred):

        return np.mean((y_true - y_pred) ** 2)

    def backward(self, X, y, y_pred):

        n = X.shape[0]

        # Output layer
        dZ3 = (2 / n) * (y_pred - y)

        dW3 = self.A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        # Second hidden layer
        dA2 = dZ3 @ self.W3.T

        dZ2 = dA2 * self.relu_derivative(self.Z2)

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # First hidden layer
        dA1 = dZ2 @ self.W2.T

        dZ1 = dA1 * self.relu_derivative(self.Z1)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent updates
        self.W3 -= self.learning_rate * dW3
        self.b3 -= self.learning_rate * db3

        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    def fit(self, X, y):

        n_samples = X.shape[0]

        for epoch in range(self.epochs):

            indices = np.random.permutation(n_samples)

            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(
                0,
                n_samples,
                self.batch_size
            ):

                end = start + self.batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                y_pred = self.forward(X_batch)

                self.backward(
                    X_batch,
                    y_batch,
                    y_pred
                )

            # Full training loss after epoch
            predictions = self.forward(X)

            loss = self.calculate_loss(y, predictions)

            self.loss_history.append(loss)

            if epoch % 20 == 0:
                print(
                    f"Epoch {epoch}, "
                    f"Loss: {loss:.6f}"
                )

        return self

    def predict(self, X):

        return self.forward(X)