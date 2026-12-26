import numpy as np

def softmax(x, axis=-1):
    """
    Convert scores into probabilities.
    Numerically stable implementation.
    """

    x = x - np.max(x, axis=axis, keepdims=True)

    exp_x = np.exp(x)

    probabilities = exp_x / np.sum(
        exp_x,
        axis=axis,
        keepdims=True
    )

    return probabilities


def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Calculate scaled dot product attention
    query: (..., seq_len_q, d_k)
    key:   (..., seq_len_k, d_k)
    value: (..., seq_len_k, d_v)
    """
    d_k = query.shape[-1]

    #step 1: Calculate similarity scores
    scores = np.matmul(
        query,
        np.swapaxes(key, -2, -1)
    )

    #step 2: scale scores

    scores = scores / np.sqrt(d_k)

    #step 3: Apply optional mask
    if mask is not None:
        scores = np.where(
            mask,
            scores,
            -1e9
        )

    #step 4: convert scores to probabilities
    attention_weights = softmax(scores, axis=-1)

    #step 5: Weighted sum of values
    output = np.matmul(
        attention_weights,
        value
    )

    return output, attention_weights


class SelfAttention:

    def __init__(self, d_model, seed=42):

        self.d_model = d_model

        rng = np.random.default_rng(seed)

        #Learnable projection matrices
        self.W_query = rng.normal(
            0, 0.1, (d_model, d_model)
        )

        self.W_key = rng.normal(
            0, 0.1, (d_model, d_model)
        )

        self.W_value = rng.normal(
            0, 0.1, (d_model, d_model)
        )

    def forward(self, x, mask=None):

        # Generate Q, K and V
        query = x @ self.W_query
        key = x @ self.W_key
        value = x @ self.W_value

        # Calculate attention
        output, weights = scaled_dot_product_attention(
            query,
            key,
            value,
            mask
        )

        return output, weights

