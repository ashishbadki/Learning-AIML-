# Experimental Report — Neural Networks from Scratch

## Objective
Implement the essential mechanics of a feed-forward neural network without numerical or deep-learning frameworks.

## Method
A fully connected network stores weights as a matrix and biases as a vector for each layer. Forward propagation computes weighted sums and applies activations. Mean squared error measures prediction error. Backpropagation applies the chain rule to compute gradients, and gradient descent updates parameters.

## Experiments
### XOR classification
Architecture: 2–4–1, sigmoid hidden and output layers. The XOR truth table is not linearly separable, so a hidden layer with nonlinear activation is required.

### House-price regression
Architecture: 1–1, linear output. The toy data uses normalized units with the relationship price = 2 × size.

## Validation
Run `python -m unittest discover -s tests -v`. The tests check activation functions, MSE, output shape, and whether the XOR model learns the four truth-table cases.

## Conclusion
The implementation demonstrates the full learning cycle: forward pass, loss calculation, backpropagation, and gradient-based parameter updates. It is intended for learning the mathematics and data flow, not production deployment.
