from sklearn.datasets import fetch_california_housing


def load_data():
    """
    Load California Housing dataset.

    Returns:
        X: Feature matrix
        y: Target values
        feature_names: Feature names
    """

    dataset = fetch_california_housing()

    X = dataset.data
    y = dataset.target

    feature_names = dataset.feature_names

    return X, y, feature_names