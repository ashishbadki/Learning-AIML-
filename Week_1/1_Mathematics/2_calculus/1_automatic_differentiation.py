import torch

# Create a variable
x = torch.tensor(3.0, requires_grad=True)

# Mathematical function
y = x ** 2 + 3 * x + 2

# Calculate derivative automatically
y.backward()

# Display output
print("Output:", y.item())

# Display derivative
print("Gradient:", x.grad.item())
