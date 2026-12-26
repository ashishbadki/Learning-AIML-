
import torch

from pytorch_implementation.attention import SelfAttention


def test_self_attention_output_shape():

    model = SelfAttention(d_model=16)

    x = torch.randn(2, 5, 16)

    output, weights = model(x)

    assert output.shape == (2, 5, 16)
    assert weights.shape == (2, 5, 5)


def test_attention_weights_sum_to_one():

    model = SelfAttention(d_model=16)

    x = torch.randn(2, 5, 16)

    output, weights = model(x)

    sums = weights.sum(dim=-1)

    expected = torch.ones(2, 5)

    assert torch.allclose(sums, expected)


def test_attention_output_is_finite():

    model = SelfAttention(d_model=16)

    x = torch.randn(2, 5, 16)

    output, weights = model(x)

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
