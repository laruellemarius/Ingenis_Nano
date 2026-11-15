import torch.nn as nn


class LossFunction(nn.Module):
    def __init__(self):
        super().__init__()

        self.loss = nn.CrossEntropyLoss()

    def forward(self, predictions, targets):
        return self.loss(
            predictions.reshape(-1, predictions.size(-1)),
            targets.reshape(-1)
        )