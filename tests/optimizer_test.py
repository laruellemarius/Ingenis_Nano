import torch
import torch.nn as nn

from optimizer import create_optimizer

# A tiny model for testing
model = nn.Linear(4, 2)

optimizer = create_optimizer(model)

# Save the initial weights
initial_weights = model.weight.detach().clone()

# Generate sample input and targets
inputs = torch.randn(3, 4)
targets = torch.randn(3, 2)

# Calculate predictions and loss
predictions = model(inputs)
loss = nn.MSELoss()(predictions, targets)

# Calculate gradients
loss.backward()

# Update parameters
optimizer.step()

# Compare weights
updated_weights = model.weight.detach()

print("Initial weights:", initial_weights)
print("Updated weights:", updated_weights)
print("Weights changed:", not torch.equal(initial_weights, updated_weights))