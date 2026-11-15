import torch
from feed_forward import FeedForward

feed_forward = FeedForward(
    embedding_dimension=64,
    hidden_dimension=256
)

sample = torch.randn(2, 4, 64)

output = feed_forward(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)
