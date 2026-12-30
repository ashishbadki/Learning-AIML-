def neuron(inputs, weights, bias):
    """
    Calculate output of an artificial neuron
    """

    #Validate dimensions
    if len(inputs) != len(weights):
        raise ValueError("Inputs and weights must be of same length")

    #Calculate weighted sum
    weighted_sum = 0
    for i in range(len(inputs)):
        weighted_sum += inputs[i]*weights[i]

    z = weighted_sum + bias

    output = max(0, z)

    return output


inputs = [4, 2, 3]
weights = [0.5, -0.2, 0.8]
bias = -1

result = neuron(inputs, weights, bias)

print("Neuron Output:", result)
