import numpy as np
class LinearRegressionGD:

    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        if epochs <= 0:
            raise ValueError("Epochs must be positive")

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weight = 0.0
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 1:
            raise ValueError("X must be one dimensional")

        if y.ndim != 1:
                raise ValueError("y must be one dimensional")

        if len(X) != len(y) or len(X) == 0:
                raise ValueError("Invalid training data")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain finite values")

        n = len(X)

        for epoch in range(self.epochs):

            #Forward propagation
            predictions = self.weight * X + self.bias

            #calculate erors
            error = y - predictions

            #calculate MSE 
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)

            #calculate gradient
            dw = -(2 / n) * np.sum(X * error)
            db = -(2 / n) * np.sum(error)

            # Update parameters
            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 1:
            raise ValueError("X must be one-dimensional")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        return self.weight * X + self.bias



X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

model = LinearRegressionGD(learning_rate=0.01,epochs=1000)

model.fit(X, y)

print("Weight:", model.weight)
print("Bias:", model.bias)

print("Prediction:", model.predict([6]))
print("Final Loss:", model.loss_history[-1])