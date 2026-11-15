
import torch.nn as nn

from attention import SelfAttention
from feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dimension,
        hidden_dimension,
        context_length
    ):
        super().__init__()

        self.attention = SelfAttention(
            embedding_dimension,
            context_length
        )

        self.feed_forward = FeedForward(
            embedding_dimension,
            hidden_dimension
        )

        self.norm1 = nn.LayerNorm(embedding_dimension)
        self.norm2 = nn.LayerNorm(embedding_dimension)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))

        return x
