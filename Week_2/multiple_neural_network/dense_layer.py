
def relu(values):
    return [max(0, value) for value in values]


def dense_layer(inputs, weights, biases):
    """
    Compute outputs for multiple neurons.

    inputs: list of input features
    weights: list of rows, one row per input feature
    biases: one bias per neuron
    """

    number_of_inputs = len(inputs)

    if len(weights) != number_of_inputs:
        raise ValueError("Weight rows must match input count")

    number_of_neurons = len(biases)

    if any(len(row) != number_of_neurons for row in weights):
        raise ValueError("Weight columns must match neuron count")

    outputs = []

    for neuron_index in range(number_of_neurons):

        weighted_sum = 0

        for input_index in range(number_of_inputs):

            weighted_sum += (
                inputs[input_index] *
                weights[input_index][neuron_index]
            )

        z = weighted_sum + biases[neuron_index]

        outputs.append(z)

    return relu(outputs)


# Example
inputs = [2, 3]

weights = [
    [0.5, -1, 0.2],
    [1, 0.5, -0.5]
]

biases = [0.1, 0, -0.2]

output = dense_layer(inputs, weights, biases)

print("Layer Output:", output)
