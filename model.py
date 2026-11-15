import torch.nn as nn

from embedding import EmbeddingLayer
from transformer_block_1 import TransformerBlock
from output_layer import OutputLayer


class IngenisModel(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_dimension,
        hidden_dimension,
        context_length
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(
            vocabulary_size,
            embedding_dimension,
            context_length
        )

        self.transformer = TransformerBlock(
            embedding_dimension,
            hidden_dimension,
            context_length
        )

        self.output = OutputLayer(
            embedding_dimension,
            vocabulary_size
        )

    def forward(self, tokens):
        x = self.embedding(tokens)
        x = self.transformer(x)
        x = self.output(x)

        return x