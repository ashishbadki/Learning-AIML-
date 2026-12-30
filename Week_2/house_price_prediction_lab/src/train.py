import numpy as np

from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.preprocessing import StandardScaler
from src.linear_regression import LinearRegression
from src.neural_network import NeuralNetwork
from src.metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)
from src.plot_results import plot_losses


def evaluate(name, y_true, y_pred):

    print(f"\n{name}")

    print(
        "MSE:",
        mean_squared_error(y_true, y_pred)
    )

    print(
        "RMSE:",
        root_mean_squared_error(y_true, y_pred)
    )

    print(
        "MAE:",
        mean_absolute_error(y_true, y_pred)
    )

    print(
        "R2:",
        r2_score(y_true, y_pred)
    )


def main():

    # 1. Load data
    X, y, feature_names = load_data()

    # 2. Train / validation / test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42
    )

    # 3. Standardize features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # 4. Reshape targets
    y_train_nn = y_train.reshape(-1, 1)

    # 5. Linear Regression
    print("\nTraining Linear Regression")

    linear_model = LinearRegression(
        learning_rate=0.01,
        epochs=1000
    )

    linear_model.fit(X_train, y_train)

    # 6. Neural Network
    print("\nTraining Neural Network")

    neural_model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden1=64,
        hidden2=32,
        learning_rate=0.001,
        epochs=200,
        batch_size=64
    )

    neural_model.fit(X_train, y_train_nn)

    # 7. Validation evaluation
    linear_val_pred = linear_model.predict(X_val)

    neural_val_pred = neural_model.predict(X_val).ravel()

    evaluate(
        "Linear Regression - Validation",
        y_val,
        linear_val_pred
    )

    evaluate(
        "Neural Network - Validation",
        y_val,
        neural_val_pred
    )

    # 8. Final test evaluation
    linear_test_pred = linear_model.predict(X_test)

    neural_test_pred = neural_model.predict(X_test).ravel()

    evaluate(
        "Linear Regression - Test",
        y_test,
        linear_test_pred
    )

    evaluate(
        "Neural Network - Test",
        y_test,
        neural_test_pred
    )

    
    plot_losses(
        linear_model.loss_history,
        neural_model.loss_history
    )


if __name__ == "__main__":
    main()