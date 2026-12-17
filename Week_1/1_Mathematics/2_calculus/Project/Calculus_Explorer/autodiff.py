
import torch


def calculate_autograd(x_value):

    # Step 1: Create a tensor that tracks gradients
    x = torch.tensor(
        x_value,
        dtype=torch.float64,
        requires_grad=True
    )

    # Step 2: Forward pass
    y = x**2 + 3*x + 2

    # Step 3: Backward pass
    y.backward()

    # Step 4: Extract the gradient
    gradient = x.grad.item()

    return y.item(), gradient



def calculate_partial_autograd(x_value, y_value):

    x = torch.tensor(
        x_value,
        dtype=torch.float64,
        requires_grad=True
    )

    y = torch.tensor(
        y_value,
        dtype=torch.float64,
        requires_grad=True
    )

    # Forward pass
    z = x**2 + 3*x*y + y**2

    # Backward pass
    z.backward()

    # Extract gradients
    dx = x.grad.item()
    dy = y.grad.item()

    return z.item(), dx, dy


if __name__ == "__main__":

    x = 2.0
    y = 3.0

    value, dx, dy = calculate_partial_autograd(x, y)

    print("PYTORCH PARTIAL DERIVATIVES")
    print("---------------------------")

    print(f"Function value: {value}")
    print(f"Partial derivative w.r.t x: {dx}")
    print(f"Partial derivative w.r.t y: {dy}")

    print(f"Gradient vector: [{dx}, {dy}]")



if __name__ == "__main__":

    x_value = 3.0

    function_value, derivative = calculate_autograd(x_value)

    print("AUTOMATIC DIFFERENTIATION")
    print("------------------------")

    print(f"Input x: {x_value}")
    print(f"Function value: {function_value}")
    print(f"PyTorch derivative: {derivative}")
