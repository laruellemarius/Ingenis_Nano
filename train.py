
import torch

from tokenizer import Tokenizer
from dataset import encode_corpus, create_sequences, create_batches
from model import IngenisModel
from loss import LossFunction
from optimizer import create_optimizer
from checkpoint import (
    save_checkpoint,
    load_checkpoint,
    save_best_checkpoint
)


# Configuration
CONTEXT_LENGTH = 32
EMBEDDING_DIMENSION = 64
HIDDEN_DIMENSION = 256
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 10
TRAIN_RATIO = 0.9
PATIENCE = 3


def evaluate(model, inputs, targets, loss_function):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        batches = create_batches(inputs, targets, BATCH_SIZE)

        for batch_inputs, batch_targets in batches:
            predictions = model(batch_inputs)
            loss = loss_function(predictions, batch_targets)

            token_count = batch_targets.numel()

            total_loss += loss.item() * token_count
            total_tokens += token_count

    return total_loss / total_tokens


def train():
    tokenizer = Tokenizer()
    tokens = encode_corpus()

    split_index = int(len(tokens) * TRAIN_RATIO)

    train_tokens = tokens[:split_index]
    validation_tokens = tokens[split_index:]

    train_inputs, train_targets = create_sequences(
        train_tokens, CONTEXT_LENGTH
    )

    validation_inputs, validation_targets = create_sequences(
        validation_tokens, CONTEXT_LENGTH
    )

    model = IngenisModel(
        vocabulary_size=len(tokenizer.vocabulary),
        embedding_dimension=EMBEDDING_DIMENSION,
        hidden_dimension=HIDDEN_DIMENSION,
        context_length=CONTEXT_LENGTH
    )

    loss_function = LossFunction()
    optimizer = create_optimizer(model, LEARNING_RATE)

    start_epoch, best_validation_loss, epochs_without_improvement = (
        load_checkpoint(model, optimizer)
    )

    print(f"Resuming from epoch {start_epoch}")
    print(f"Best validation loss: {best_validation_loss:.4f}")

    for epoch in range(start_epoch, start_epoch + EPOCHS):
        model.train()

        permutation = torch.randperm(len(train_inputs))

        shuffled_inputs = train_inputs[permutation]
        shuffled_targets = train_targets[permutation]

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
            loss = loss_function(predictions, batch_targets)

            loss.backward()
            optimizer.step()

            token_count = batch_targets.numel()

            total_loss += loss.item() * token_count
            total_tokens += token_count

        training_loss = total_loss / total_tokens

        validation_loss = evaluate(
            model,
            validation_inputs,
            validation_targets,
            loss_function
        )

        print(
            f"Epoch {epoch + 1} "
            f"| Training loss: {training_loss:.4f} "
            f"| Validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            save_best_checkpoint(
                model,
                epoch + 1,
                validation_loss
            )

            print("New best checkpoint saved!")

        else:
            epochs_without_improvement += 1

        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            best_validation_loss,
            epochs_without_improvement
        )

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break


if __name__ == "__main__":
    train()
