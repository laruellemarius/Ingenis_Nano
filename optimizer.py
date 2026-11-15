import torch.optim as optim


def create_optimizer(model, learning_rate=0.001):
    return optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )