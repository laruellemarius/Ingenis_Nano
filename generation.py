
from pathlib import Path

import torch

from tokenizer import Tokenizer
from model import IngenisModel
from checkpoint import BEST_CHECKPOINT_PATH


# Model configuration — must match train.py
CONTEXT_LENGTH = 64
EMBEDDING_DIMENSION = 64
HIDDEN_DIMENSION = 128

TOKENIZER_PATH = (
    Path(__file__).parent / "tokenizer" / "ingenis_bpe.json"
)


def load_model():
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_PATH)

    model = IngenisModel(
        vocabulary_size=tokenizer.get_vocab_size(),
        embedding_dimension=EMBEDDING_DIMENSION,
        hidden_dimension=HIDDEN_DIMENSION,
        context_length=CONTEXT_LENGTH
    )

    checkpoint = torch.load(
        BEST_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=150,
    temperature=0.6,
    top_k=10,
    stop_at_sentence=True
):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    tokens = tokenizer.encode(prompt)

    if not tokens:
        raise ValueError("Prompt cannot be empty.")

    generated = torch.tensor([tokens], dtype=torch.long)

    # Identify special tokens using the tokenizer's vocabulary.
    special_token_ids = {
        tokenizer.tokenizer.token_to_id(token)
        for token in tokenizer.special_tokens
        if tokenizer.tokenizer.token_to_id(token) is not None
    }

    end_token_id = tokenizer.tokenizer.token_to_id("<|end|>")
    unknown_token_id = tokenizer.tokenizer.token_to_id("<|unk|>")

    with torch.no_grad():
        for step in range(max_new_tokens):
            context = generated[:, -CONTEXT_LENGTH:]

            predictions = model(context)

            next_token_logits = predictions[:, -1, :].clone()

            # Prevent unknown and speaker-marker tokens from being generated.
            for token_id in special_token_ids:
                if token_id != end_token_id:
                    next_token_logits[:, token_id] = float("-inf")

            # Keep only the top_k most likely tokens.
            if top_k is not None:
                k = min(top_k, next_token_logits.size(-1))
                top_values, _ = torch.topk(next_token_logits, k)
                min_value = top_values[:, -1].unsqueeze(-1)

                next_token_logits[
                    next_token_logits < min_value
                ] = float("-inf")

            probabilities = torch.softmax(
                next_token_logits / temperature,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_token_id = next_token.item()

            generated = torch.cat(
                (generated, next_token),
                dim=1
            )

            # Stop when the model generates the end-of-turn token.
            if end_token_id is not None and next_token_id == end_token_id:
                break

            # Stop after a generated token completes a sentence.
            if stop_at_sentence and step >= 40:
                latest_token = tokenizer.decode([next_token_id]).rstrip()

                if latest_token.endswith((".", "!", "?")):
                    break

    return tokenizer.decode(generated[0].tolist())


if __name__ == "__main__":
    model, tokenizer = load_model()

    prompt = "The future of technology"

    result = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=150
    )

    print(result)
