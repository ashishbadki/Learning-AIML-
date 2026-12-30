def mean_squared_error(predictions, targets):
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("Predictions and targets must have equal non-zero length.")
    return sum((p - y) ** 2 for p, y in zip(predictions, targets)) / len(predictions)

def half_squared_error_derivative(prediction, target):
    # Derivative of 0.5 * (prediction - target)^2
    return prediction - target
