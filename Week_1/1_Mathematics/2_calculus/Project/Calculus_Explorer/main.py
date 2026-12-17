
from manual_derivatives import (
    function,
    analytical_derivative
)

from numerical_derivatives import (
    forward_difference,
    central_difference
)

from autodiff import calculate_autograd


def absolute_error(calculated, actual):
    return abs(calculated - actual)


def relative_error(calculated, actual):
    if actual == 0:
        return None

    return abs(calculated - actual) / abs(actual)


def compare_derivatives(x):

    actual = analytical_derivative(x)

    forward = forward_difference(x)
    central = central_difference(x)

    _, autodiff = calculate_autograd(x)

    results = {
        "Analytical": actual,
        "Forward Difference": forward,
        "Central Difference": central,
        "PyTorch Autograd": autodiff
    }

    print(f"\nResults for x = {x}")
    print("-" * 75)

    print(
        f"{'Method':<25}"
        f"{'Derivative':<18}"
        f"{'Absolute Error':<18}"
        f"{'Relative Error'}"
    )

    print("-" * 75)

    for method, value in results.items():

        abs_err = absolute_error(value, actual)
        rel_err = relative_error(value, actual)

        rel_text = (
            "N/A" if rel_err is None
            else f"{rel_err:.10f}"
        )

        print(
            f"{method:<25}"
            f"{value:<18.10f}"
            f"{abs_err:<18.10f}"
            f"{rel_text}"
        )


if __name__ == "__main__":

    test_values = [1, 2, 3, 5, 10]

    for x in test_values:
        compare_derivatives(x)
