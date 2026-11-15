
from pathlib import Path

import torch


def load_corpus():
    corpus_path = Path(__file__).parent / "data" / "corpus.txt"

    with open(corpus_path, "r", encoding="utf-8") as file:
        text = file.read()

    return text.replace("\r\n", "\n")


def encode_corpus(tokenizer):
    text = load_corpus()
    tokens = tokenizer.encode(text)

    return torch.tensor(tokens, dtype=torch.long)


def create_sequences(tokens, sequence_length, stride=None):
    if stride is None:
        stride = sequence_length

    inputs = []
    targets = []

    for i in range(0, len(tokens) - sequence_length, stride):
        inputs.append(tokens[i:i + sequence_length])
        targets.append(tokens[i + 1:i + sequence_length + 1])

    return torch.stack(inputs), torch.stack(targets)


def create_batches(inputs, targets, batch_size):
    batches = []

    for i in range(0, len(inputs), batch_size):
        input_batch = inputs[i:i + batch_size]
        target_batch = targets[i:i + batch_size]

        batches.append((input_batch, target_batch))

    return batches
