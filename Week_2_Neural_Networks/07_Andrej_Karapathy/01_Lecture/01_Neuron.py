#Working with single neuron
#Implementing a single neuron with random weights and bias, and using the tanh activation function to compute the output based on input features.
from multiprocessing.sharedctypes import Value
import math
import random


class Neuron:
    def __init__(self, nin):
        self.w = [random.uniform(-1, 1) for _ in range(nin)]
        self.b = random.uniform(-1, 1)

    def __call__(self, x):
        # Weighted sum of inputs and bias
        act = sum(wi * xi for wi, xi in zip(self.w, x)) + self.b
        out = math.tanh(act)
        return out



#Working with multiple neurons

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x   


x = [2, 3, 4]
n = MLP(3, [4, 4, 1])
print(n(x))

xs = [[2, 3, 4], [5, 6, 7], [8, 9, 10]]
ys = [1.0, -1.0, -1.0, 1.0]

ypred = [n(x) for x in xs]
print(ypred)