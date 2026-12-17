
from manual_derivatives import function


def forward_difference(x, h=0.001):
    """
    Forward difference approximation.
    """
    return (function(x + h) - function(x)) / h


def central_difference(x, h=0.001):
    """
    Central difference approximation.
    """
    return (
        function(x + h) - function(x - h)
    ) / (2 * h)


if __name__ == "__main__":

    x = 3

    forward_result = forward_difference(x)
    central_result = central_difference(x)

    print("NUMERICAL DIFFERENTIATION")
    print("------------------------")

    print(f"Input x: {x}")
    print(f"Forward Difference: {forward_result:.8f}")
    print(f"Central Difference: {central_result:.8f}")

    print("\nExpected derivative: 9")

    print(
        f"Forward Error: "
        f"{abs(9 - forward_result):.8f}"
    )

    print(
        f"Central Error: "
        f"{abs(9 - central_result):.8f}"
    )
