import torch

from transformer_block_1 import TransformerBlock

transformer_block_1 = TransformerBlock(
    embedding_dimension=64,
    hidden_dimension=256,
    context_length=32
)

sample = torch.randn(2, 4, 64)

output = transformer_block_1(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)