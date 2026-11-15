class Tokenizer:
    def __init__(self):
        self.characters = (
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789"
            ",.!?-_():;'\"&=+ \n"
        )
        self.special_tokens = [
            "<UNK>",
            "<PAD>",
            "<BOS>",
            "<EOS>"
        ]

        self.vocabulary = self.special_tokens + list(self.characters)

        self.char_to_id = {
            char: index
            for index, char in enumerate(self.vocabulary)
        }

        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }

    def encode(self, text):
        tokens = []

        for char in text:
            if char not in self.char_to_id:
                raise ValueError(
                    "Ingenis 0.1 does not support these characters yet."
                )

            tokens.append(self.char_to_id[char])

        return tokens

    def decode(self, tokens):
        text = ""

        for token_id in tokens:
            char = self.id_to_char[token_id]
            text += char

        return text