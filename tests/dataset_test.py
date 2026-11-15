import torch
from dataset import create_sequences, create_batches

sample = torch.tensor([10, 20, 30, 40, 50, 60])

inputs, targets = create_sequences(sample, 3)

batches = create_batches(inputs, targets, batch_size=2)

for index, (input_batch, target_batch) in enumerate(batches):
    print(f"Batch {index + 1}:")
    print("Inputs:", input_batch)
    print("Targets:", target_batch)
    print("Shape:", input_batch.shape)