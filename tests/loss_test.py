import torch
from loss import LossFunction

loss_function = LossFunction()

# 2 sequences, 4 positions, 79 possible tokens
predictions = torch.randn(2, 4, 79)

# Correct next-token IDs
targets = torch.randint(0, 79, (2, 4))

loss = loss_function(predictions, targets)

print("Predictions shape:", predictions.shape)
print("Targets shape:", targets.shape)
print("Loss:", loss.item())