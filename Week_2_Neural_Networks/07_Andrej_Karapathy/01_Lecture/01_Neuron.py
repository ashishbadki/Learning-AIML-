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



x = [2.0, 3.0]
n = Neuron(2)
print(n(x)) 


