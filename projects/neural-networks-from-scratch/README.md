# Neural Networks from Scratch

A small educational neural-network implementation using **pure Python**.
The core implementation uses no NumPy, TensorFlow, PyTorch, or scikit-learn.

## What this project demonstrates

- Artificial neurons: weighted sum plus bias
- Dense / fully connected layers
- Sigmoid, tanh, ReLU, and linear activations
- Forward propagation
- Mean squared error
- Backpropagation using the chain rule
- Gradient-descent parameter updates
- XOR classification and a simple house-price regression example

## Requirements

- Python 3.10+
- No third-party packages required

## Run

From the project root:

```bash
python -m unittest discover -s tests -v
python examples/train_xor.py
python examples/train_house_price.py
```

On some macOS setups, use `python3` instead of `python`.

## Architecture

The XOR model is `2 -> 4 -> 1`:
- 2 input features
- 4 sigmoid hidden neurons
- 1 sigmoid output neuron

The hidden layer is necessary because XOR is not linearly separable.

## Training loop

For each training example:

1. Forward pass: compute activations layer by layer.
2. Loss: compare prediction with target using MSE.
3. Backpropagation: propagate gradients backward using the chain rule.
4. Update: subtract learning-rate-scaled gradients from weights and biases.

## Important implementation note

This project uses online (one-example-at-a-time) gradient updates. The displayed epoch loss is the average of the per-example losses measured immediately before each example's update, so it is a useful training trace, not a strict evaluation loss computed with one fixed set of weights.

## Limitations

This is an educational implementation, not a production deep-learning framework. It omits vectorized computation, automatic differentiation, advanced optimizers, regularization, batching, and robust model serialization.
