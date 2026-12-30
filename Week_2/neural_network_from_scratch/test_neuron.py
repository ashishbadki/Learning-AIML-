from neuron import neuron


def test_positive_output():
    result = neuron(
        [2, 3, 1],
        [0.5, 0.8, -0.4],
        0.2
    )
    assert result == 3.2


def test_negative_output():
    result = neuron(
        [1, 2],
        [-2, -3],
        0
    )
    assert result == 0


def test_zero_input():
    result = neuron(
        [0, 0],
        [0.5, 0.8],
        0.2
    )
    assert result == 0.2


def test_dimension_mismatch():
    try:
        neuron([1, 2], [0.5], 0)
    except ValueError:
        return

    assert False, "Expected ValueError"


print("All neuron tests passed!")
