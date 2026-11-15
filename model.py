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
        context_length,
        num_layers=3,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(
            vocabulary_size,
            embedding_dimension,
            context_length
        )

        self.embed_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dimension,
                hidden_dimension,
                context_length
            )
            for _ in range(num_layers)
        ])

        self.block_dropout = nn.Dropout(dropout)

        self.output = OutputLayer(
            embedding_dimension,
            vocabulary_size
        )

    def forward(self, tokens):
        x = self.embedding(tokens)
        x = self.embed_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.block_dropout(x)
        x = self.output(x)

        return x
