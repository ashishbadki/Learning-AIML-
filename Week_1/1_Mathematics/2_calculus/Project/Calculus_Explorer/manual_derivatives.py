def function(x):
    """
    Original mathematical function:
        f(x) = x^2 + 3x + 2
    """

    return x**2 + 3*x + 2

def analytical_derivative(x):
    """
    Analytical derivative: 
        f'(x) = 2x + 3
    """
    return 2*x + 3


if __name__ == "__main__":

    x = 3

    original_value = function(x)

    derivative_value = analytical_derivative(x)

    print("Caculus Explorer")

    print(f"Input x: {x}")
    print(f"Original function f(x): {original_value}")
    print(f"Analytical derivative f'(x): {derivative_value}")
