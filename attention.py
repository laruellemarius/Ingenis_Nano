
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, embedding_dimension, context_length):
        super().__init__()

        self.query = nn.Linear(embedding_dimension, embedding_dimension)
        self.key = nn.Linear(embedding_dimension, embedding_dimension)
        self.value = nn.Linear(embedding_dimension, embedding_dimension)

        self.scale = embedding_dimension ** 0.5

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / self.scale

        sequence_length = x.size(1)
        mask = self.causal_mask[:sequence_length, :sequence_length]

        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        output = weights @ V

        return output
