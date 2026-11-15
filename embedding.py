import torch.nn as nn
import torch

class EmbeddingLayer(nn.Module):
    def __init__(self, vocabulary_size, embedding_dimension):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dimension
        )

    def forward(self, tokens):
        return self.embedding(tokens)


class EmbeddingLayer(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_dimension,
        context_length
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dimension
        )

        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dimension
        )

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1))

        token_vectors = self.embedding(tokens)
        position_vectors = self.position_embedding(positions)

        return token_vectors + position_vectors