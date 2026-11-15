
from generation import load_model, generate_text


def main():
    print("================================")
    print("       SysCall Ingenis 0.3")
    print("================================")
    print("Type 'exit' to quit.\n")

    model, tokenizer = load_model()

    while True:
        prompt = input("You: ")

        if prompt.lower() == "exit":
            print("Ingenis: Goodbye!")
            break

        if not prompt.strip():
            continue

        try:
            response = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=100
            )

            # Decode only the newly generated tokens.
            prompt_tokens = tokenizer.encode(prompt)
            response_tokens = tokenizer.encode(response)

            continuation_tokens = response_tokens[len(prompt_tokens):]
            continuation = tokenizer.decode(continuation_tokens)

            print(f"Ingenis: {continuation.strip()}\n")

        except ValueError as error:
            print(f"Error: {error}\n")


if __name__ == "__main__":
    main()
