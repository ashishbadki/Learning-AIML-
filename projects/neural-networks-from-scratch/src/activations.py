import math

def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

def sigmoid_derivative_from_output(a):
    return a * (1.0 - a)

def relu(x):
    return max(0.0, x)

def relu_derivative(x):
    return 1.0 if x > 0.0 else 0.0

def tanh(x):
    return math.tanh(x)

def tanh_derivative_from_output(a):
    return 1.0 - a * a

def activate(name, x):
    if name == "sigmoid":
        return sigmoid(x)
    if name == "relu":
        return relu(x)
    if name == "tanh":
        return tanh(x)
    if name == "linear":
        return x
    raise ValueError(f"Unsupported activation: {name}")

def derivative(name, z, a):
    if name == "sigmoid":
        return sigmoid_derivative_from_output(a)
    if name == "relu":
        return relu_derivative(z)
    if name == "tanh":
        return tanh_derivative_from_output(a)
    if name == "linear":
        return 1.0
    raise ValueError(f"Unsupported activation: {name}")
