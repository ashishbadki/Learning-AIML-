
import math


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def tanh(x):
    return math.tanh(x)


def relu(x):
    return max(0, x)


def swish(x):
    return x * sigmoid(x)


# Testing
print("Sigmoid:", sigmoid(2))
print("Tanh:", tanh(2))
print("ReLU:", relu(-2))
print("Swish:", swish(2))


