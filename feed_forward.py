import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, embedding_dimension, hidden_dimension):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dimension, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, embedding_dimension)
        )

    def forward(self, x):
        return self.network(x)
