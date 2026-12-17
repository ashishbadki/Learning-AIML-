
def function(x, y):
    """
    f(x,y) = x^2 + 3xy + y^2
    """
    return x**2 + 3*x*y + y**2


def partial_x(x, y):
    """
    df/dx = 2x + 3y
    """
    return 2*x + 3*y


def partial_y(x, y):
    """
    df/dy = 3x + 2y
    """
    return 3*x + 2*y


if __name__ == "__main__":

    x = 2.0
    y = 3.0

    result = function(x, y)

    dx = partial_x(x, y)
    dy = partial_y(x, y)

    print("MANUAL PARTIAL DERIVATIVES")
    print("-------------------------")

    print(f"x = {x}, y = {y}")
    print(f"Function value: {result}")

    print(f"Partial derivative w.r.t x: {dx}")
    print(f"Partial derivative w.r.t y: {dy}")

    print(f"Gradient vector: [{dx}, {dy}]")
