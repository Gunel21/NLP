
import torch
from pathlib import Path

from config import device
from tokenizer import encode, decode
from model import GPTLanguageModel


# Initialize model
model = GPTLanguageModel().to(device)

# Checkpoint path
checkpoint_path = (
    Path(__file__).resolve().parent.parent
    / "checkpoints"
    / "gpt_model.pth"
)

# Load trained weights
state_dict = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

# Remove unused attention head
state_dict = {
    name: param
    for name, param in state_dict.items()
    if not name.startswith("sa_head.")
}

# Load weights into the model
model.load_state_dict(state_dict)


# Set evaluation mode
model.eval()


# Text generation
def generate_text(prompt, max_new_tokens=500):

    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        output = model.generate(context, max_new_tokens)

    return decode(output[0].tolist())


if __name__ == "__main__":
    prompt = input("Enter your prompt: ")

    print("\nGenerated text:\n")
    print(generate_text(prompt))
