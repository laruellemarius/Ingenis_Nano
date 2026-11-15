import torch.nn as nn


class OutputLayer(nn.Module):
    def __init__(self, embedding_dimension, vocabulary_size):
        super().__init__()

        self.projection = nn.Linear(
            embedding_dimension,
            vocabulary_size
        )

    def forward(self, x):
        return self.projection(x)