import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=0.01, epochs=1000):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

        self.loss_history = []

    def predict(self, X):

        return np.dot(X, self.weights) + self.bias

    def calculate_loss(self, y_true, y_pred):

        return np.mean((y_true - y_pred) ** 2)

    def fit(self, X, y):

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for epoch in range(self.epochs):

            # Forward propagation
            y_pred = self.predict(X)

            # Calculate error
            error = y_pred - y

            # Calculate gradients
            dw = (2 / n_samples) * np.dot(X.T, error)

            db = (2 / n_samples) * np.sum(error)

            # Update parameters
            self.weights -= self.learning_rate * dw

            self.bias -= self.learning_rate * db

            # Calculate loss
            loss = self.calculate_loss(y, y_pred)

            self.loss_history.append(loss)

            if epoch % 100 == 0:
                print(
                    f"Epoch {epoch}, "
                    f"Loss: {loss:.6f}"
                )

        return self