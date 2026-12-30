
from dense_layer import dense_layer


def test_three_neurons():
    result = dense_layer(
        [2, 3],
        [
            [0.5, -1, 0.2],
            [1, 0.5, -0.5]
        ],
        [0.1, 0, -0.2]
    )

    assert result == [4.1, 0, 0]


def test_all_negative():
    result = dense_layer(
        [1, 2],
        [
            [-1, -2],
            [-1, -1]
        ],
        [0, 0]
    )

    assert result == [0, 0]


def test_invalid_dimensions():
    try:
        dense_layer([1, 2], [[0.5]], [0.1])
    except ValueError:
        return

    assert False, "Expected ValueError"


test_three_neurons()
test_all_negative()
test_invalid_dimensions()

print("All dense layer tests passed!")
