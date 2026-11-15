
from pathlib import Path

from tokenizers import Tokenizer as BPETokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class Tokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.special_tokens = [
            "<|unk|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
        ]

        self.tokenizer = BPETokenizer(
            BPE(unk_token="<|unk|>")
        )

        self.tokenizer.pre_tokenizer = ByteLevel()
        self.tokenizer.decoder = ByteLevelDecoder()

    def train(self, corpus_path):
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
            initial_alphabet=ByteLevel.alphabet(),
        )

        self.tokenizer.train(
            files=[str(corpus_path)],
            trainer=trainer,
        )

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    def load(self, path):
        self.tokenizer = BPETokenizer.from_file(str(path))

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()


if __name__ == "__main__":
    tokenizer = Tokenizer(vocab_size=8000)

    tokenizer.train("data/corpus.txt")
    tokenizer.save("tokenizer/ingenis_bpe.json")

    print("Vocabulary size:", tokenizer.get_vocab_size())