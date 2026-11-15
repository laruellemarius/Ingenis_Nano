
import torch

from tokenizer import Tokenizer
from dataset import encode_corpus, create_sequences, create_batches
from model import IngenisModel
from loss import LossFunction
from optimizer import create_optimizer


# Configuration
CONTEXT_LENGTH = 32
EMBEDDING_DIMENSION = 64
HIDDEN_DIMENSION = 256
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 10


def train():
    tokenizer = Tokenizer()
    tokens = encode_corpus()

    inputs, targets = create_sequences(
        tokens,
        CONTEXT_LENGTH
    )

    model = IngenisModel(
        vocabulary_size=len(tokenizer.vocabulary),
        embedding_dimension=EMBEDDING_DIMENSION,
        hidden_dimension=HIDDEN_DIMENSION,
        context_length=CONTEXT_LENGTH
    )

    loss_function = LossFunction()
    optimizer = create_optimizer(model, LEARNING_RATE)

    model.train()

    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(inputs))

        shuffled_inputs = inputs[permutation]
        shuffled_targets = targets[permutation]

        batches = create_batches(
            shuffled_inputs,
            shuffled_targets,
            BATCH_SIZE
        )

        total_loss = 0.0
        total_tokens = 0

        for batch_inputs, batch_targets in batches:
            optimizer.zero_grad()

            predictions = model(batch_inputs)

            loss = loss_function(
                predictions,
                batch_targets
            )

            loss.backward()
            optimizer.step()

            token_count = batch_targets.numel()

            total_loss += loss.item() * token_count
            total_tokens += token_count

        average_loss = total_loss / total_tokens

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )


if __name__ == "__main__":
    train()
