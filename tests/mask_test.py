import torch
from attention import SelfAttention

torch.manual_seed(42)

attention = SelfAttention(
    embedding_dimension=64,
    context_length=4
)

input_a = torch.randn(1, 4, 64)
input_b = input_a.clone()

input_b[0, 3] = torch.randn(64)

output_a = attention(input_a)
output_b = attention(input_b)

print(torch.allclose(output_a[:, :3], output_b[:, :3]))