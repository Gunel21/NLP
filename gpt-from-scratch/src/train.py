
import torch
from pathlib import Path

from config import (
    batch_size,
    block_size,
    max_iters,
    eval_interval,
    eval_iters,
    learning_rate,
    device,
)

from tokenizer import text, encode
from model import GPTLanguageModel

torch.manual_seed(1337)


# Train and validation split
data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


# Data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data

    ix = torch.randint(len(data) - block_size, (batch_size,))

    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])

    x, y = x.to(device), y.to(device)

    return x, y


# Evaluate training and validation loss
@torch.no_grad()
def estimate_loss(model):
    out = {}

    model.eval()

    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            X, Y = get_batch(split)

            logits, loss = model(X, Y)
            losses[k] = loss.item()

        out[split] = losses.mean()

    model.train()

    return out


# Training pipeline
def train():

    model = GPTLanguageModel().to(device)

    print("Device:", device)
    print("Total parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate
    )

    for step in range(max_iters):

        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)

            print(
                f"Step {step}: "
                f"Train loss {losses['train']:.4f}, "
                f"Validation loss {losses['val']:.4f}"
            )

        xb, yb = get_batch('train')

        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save trained model
    checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        checkpoint_dir / "gpt_model.pth"
    )

    print("Model saved successfully!")


if __name__ == "__main__":
    train()
