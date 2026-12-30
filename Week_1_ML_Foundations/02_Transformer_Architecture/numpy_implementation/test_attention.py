
import numpy as np

from numpy_implementation.attention import (
    SelfAttention,
    scaled_dot_product_attention,
    softmax
)


def test_softmax():

    scores = np.array([1.0, 2.0, 3.0])

    probabilities = softmax(scores)

    assert np.allclose(
        probabilities.sum(),
        1.0
    )


def test_attention():

    rng = np.random.default_rng(42)

    query = rng.normal(size=(4, 8))
    key = rng.normal(size=(4, 8))
    value = rng.normal(size=(4, 8))

    output, weights = scaled_dot_product_attention(
        query,
        key,
        value
    )

    assert output.shape == (4, 8)
    assert weights.shape == (4, 4)

    assert np.allclose(
        weights.sum(axis=-1),
        1.0
    )


def test_self_attention():

    rng = np.random.default_rng(42)

    x = rng.normal(size=(5, 16))

    model = SelfAttention(d_model=16)

    output, weights = model.forward(x)

    assert output.shape == (5, 16)
    assert weights.shape == (5, 5)


if __name__ == "__main__":

    test_softmax()
    test_attention()
    test_self_attention()

    print("All tests passed!")
