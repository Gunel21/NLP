from pathlib import Path

# Load the dataset
data_path = Path(__file__).resolve().parent.parent / "data" / "input.txt"

with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

# Build character vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Character-to-index and index-to-character mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# Encoding and decoding
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

if __name__ == "__main__":
    print("Vocabulary size:", vocab_size)
    print("Encoded:", encode("hello"))
    print("Decoded:", decode(encode("hello")))