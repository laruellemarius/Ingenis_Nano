
from generation import load_model, generate_text


def main():
    print("================================")
    print("       SysCall Ingenis 0.1")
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

            # Remove the original prompt from the displayed continuation
            continuation = response[len(prompt):]

            print(f"Ingenis: {continuation}\n")

        except ValueError as error:
            print(f"Error: {error}\n")


if __name__ == "__main__":
    main()
