
import torch

from tokenizer import Tokenizer
from model import IngenisModel
from checkpoint import BEST_CHECKPOINT_PATH


# Model configuration
CONTEXT_LENGTH = 32
EMBEDDING_DIMENSION = 64
HIDDEN_DIMENSION = 256


def load_model():
    tokenizer = Tokenizer()

    model = IngenisModel(
        vocabulary_size=len(tokenizer.vocabulary),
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
    max_new_tokens=100,
    temperature=1.0
):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    tokens = tokenizer.encode(prompt)

    if not tokens:
        raise ValueError("Prompt cannot be empty.")

    generated = torch.tensor([tokens], dtype=torch.long)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = generated[:, -CONTEXT_LENGTH:]

            predictions = model(context)

            next_token_logits = predictions[:, -1, :].clone()

            # Prevent unused special tokens from being generated
            next_token_logits[:, :len(tokenizer.special_tokens)] = float("-inf")

            probabilities = torch.softmax(
                next_token_logits / temperature,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            generated = torch.cat(
                (generated, next_token),
                dim=1
            )

    return tokenizer.decode(generated[0].tolist())


if __name__ == "__main__":
    model, tokenizer = load_model()

    prompt = "The future of technology"

    result = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=100
    )

    print(result)
