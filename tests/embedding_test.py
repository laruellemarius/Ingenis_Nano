import torch
from embedding import EmbeddingLayer
from tokenizer import Tokenizer

tokenizer = Tokenizer()

embedding = EmbeddingLayer(
    vocabulary_size=len(tokenizer.vocabulary),
    embedding_dimension=64
)

sample = torch.tensor([4, 12, 25])

output = embedding(sample)

print("Output:", output)
print("Shape:", output.shape)

