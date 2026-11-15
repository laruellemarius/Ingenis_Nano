
import torch

from attention import SelfAttention
from embedding import EmbeddingLayer
from tokenizer import Tokenizer


tokenizer = Tokenizer()

embedding = EmbeddingLayer(
    vocabulary_size=len(tokenizer.vocabulary),
    embedding_dimension=64,
    context_length=32
)

attention = SelfAttention(
    embedding_dimension=64,
    context_length=32
)

sample = torch.tensor([
    [4, 12, 25, 30],
    [8, 15, 22, 31]
])

embedded = embedding(sample)
output = attention(embedded)

print("Input shape:", embedded.shape)
print("Output shape:", output.shape)
print("Output:", output)
