from tokenizer import Tokenizer


tokenizer = Tokenizer()

original = "Hello, Ingenis!"
encoded = tokenizer.encode(original)
decoded = tokenizer.decode(encoded)

print(encoded)
print(decoded)
print(original == decoded)


