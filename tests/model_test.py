import torch
from model import IngenisModel

model = IngenisModel(
    vocabulary_size=79,
    embedding_dimension=64,
    hidden_dimension=256,
    context_length=32
)

sample = torch.randint(0, 79, (2, 4))

output = model(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)
print("Output sample:", output[0, 0])