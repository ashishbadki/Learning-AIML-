import random
from .activations import activate, derivative
from .losses import mean_squared_error

class DenseLayer:
    """Fully-connected layer. Weights are stored as [output_neuron][input_neuron]."""
    def __init__(self, input_size, output_size, activation, rng):
        if input_size <= 0 or output_size <= 0:
            raise ValueError("Layer dimensions must be positive.")
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        # Xavier-style initialization for sigmoid/tanh; small random weights.
        limit = (6.0 / (input_size + output_size)) ** 0.5
        self.weights = [
            [rng.uniform(-limit, limit) for _ in range(input_size)]
            for _ in range(output_size)
        ]
        self.biases = [0.0 for _ in range(output_size)]
        self.last_input = None
        self.last_z = None
        self.last_output = None

    def forward(self, inputs):
        if len(inputs) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} inputs, received {len(inputs)}."
            )
        self.last_input = list(inputs)
        self.last_z = []
        self.last_output = []
        for weights, bias in zip(self.weights, self.biases):
            z = sum(w * x for w, x in zip(weights, inputs)) + bias
            self.last_z.append(z)
            self.last_output.append(activate(self.activation, z))
        return list(self.last_output)

    def backward(self, upstream_gradient):
        """Return dL/d(input) and accumulate dL/dW, dL/db for this example."""
        if len(upstream_gradient) != self.output_size:
            raise ValueError("Gradient size does not match layer output size.")
        delta = [
            g * derivative(self.activation, z, a)
            for g, z, a in zip(upstream_gradient, self.last_z, self.last_output)
        ]
        grad_inputs = [
            sum(self.weights[j][i] * delta[j] for j in range(self.output_size))
            for i in range(self.input_size)
        ]
        grad_weights = [
            [delta[j] * self.last_input[i] for i in range(self.input_size)]
            for j in range(self.output_size)
        ]
        grad_biases = list(delta)
        return grad_inputs, grad_weights, grad_biases

    def apply_gradients(self, grad_weights, grad_biases, learning_rate):
        for j in range(self.output_size):
            for i in range(self.input_size):
                self.weights[j][i] -= learning_rate * grad_weights[j][i]
            self.biases[j] -= learning_rate * grad_biases[j]


class NeuralNetwork:
    def __init__(self, layer_sizes, activations, seed=42):
        if len(layer_sizes) < 2:
            raise ValueError("A network needs an input and output layer.")
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Provide one activation for each Dense layer.")
        rng = random.Random(seed)
        self.layers = [
            DenseLayer(layer_sizes[i], layer_sizes[i + 1], activations[i], rng)
            for i in range(len(layer_sizes) - 1)
        ]

    def forward(self, inputs):
        output = list(inputs)
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def predict(self, inputs):
        return self.forward(inputs)

    def train_one(self, inputs, targets, learning_rate):
        predictions = self.forward(inputs)
        if len(predictions) != len(targets):
            raise ValueError("Target size must match network output size.")
        loss = mean_squared_error(predictions, targets)
        # MSE derivative is 2/n * (prediction-target). The factor 2 is retained.
        gradient = [
            2.0 * (p - y) / len(targets)
            for p, y in zip(predictions, targets)
        ]

        layer_gradients = []
        for layer in reversed(self.layers):
            gradient, grad_w, grad_b = layer.backward(gradient)
            layer_gradients.append((grad_w, grad_b))

        # Apply only after all backward passes, so earlier layers use old weights.
        for layer, (grad_w, grad_b) in zip(self.layers, reversed(layer_gradients)):
            layer.apply_gradients(grad_w, grad_b, learning_rate)
        return loss

    def fit(self, dataset, epochs=5000, learning_rate=0.8, shuffle=True, seed=123,
            print_every=500):
        rng = random.Random(seed)
        history = []
        for epoch in range(1, epochs + 1):
            samples = list(dataset)
            if shuffle:
                rng.shuffle(samples)
            total_loss = 0.0
            for inputs, targets in samples:
                total_loss += self.train_one(inputs, targets, learning_rate)
            epoch_loss = total_loss / len(samples)
            history.append(epoch_loss)
            if print_every and (epoch == 1 or epoch % print_every == 0):
                print(f"Epoch {epoch:5d} | loss = {epoch_loss:.8f}")
        return history
