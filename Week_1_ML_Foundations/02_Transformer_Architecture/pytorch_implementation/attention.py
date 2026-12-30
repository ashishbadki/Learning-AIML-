
import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, d_model):

        super().__init__()

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.scale = math.sqrt(d_model)

    def forward(self, x, mask=None):

        # Generate Q, K and V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        ) / self.scale

        # Apply optional mask
        if mask is not None:
            scores = scores.masked_fill(
                ~mask,
                float("-inf")
            )

        # Softmax
        weights = torch.softmax(
            scores,
            dim=-1
        )

        # Weighted sum
        output = torch.matmul(
            weights,
            V
        )

        return output, weights
