import torch
from output_layer import OutputLayer

output_layer = OutputLayer(
    embedding_dimension=64,
    vocabulary_size=79
)

sample = torch.randn(2, 4, 64)

output = output_layer(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)
print("Sample logits:", output[0, 0])