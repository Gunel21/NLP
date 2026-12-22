
# Mini-GPT from Scratch

A small character-level GPT model implemented from scratch in PyTorch, following Andrej Karpathy's tutorial.

This project was built to understand how GPT models work internally, from tokenization and self-attention to Transformer blocks and text generation.

## Interactive 3D Architecture

Explore the model architecture, tensor shapes, attention heads, and data flow through an interactive 3D visualization.

[Explore 3D Architecture](https://gunel21.github.io/NLP/gpt-from-scratch/docs/index.html)

## Model Configuration

| Parameter | Value |
|---|---:|
| Vocabulary size | 65 |
| Context length | 32 |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer blocks | 4 |
| Batch size | 16 |
| Training iterations | 5,000 |
| Total parameters | 209,729 |

## Training Results

The model was trained on the Tiny Shakespeare dataset.

| Metric | Loss |
|---|---:|
| Training loss | 1.6491 |
| Validation loss | 1.8177 |

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python src/train.py
```

Generate text using the trained model:

```bash
python src/generate.py
```

## Notebook

The original learning notebook, including step-by-step experiments, explanations, and visualizations, is available [here](notebooks/gpt.ipynb).

## Acknowledgements

This project is an educational implementation based on Andrej Karpathy's tutorial:

- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [Tiny Shakespeare Dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

This is a small experimental language model built for learning purposes, not a production-level GPT system.
