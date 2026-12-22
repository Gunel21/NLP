import torch

# Training hyperparameters
batch_size = 16
block_size = 32
max_iters = 5000
eval_interval = 100
learning_rate = 1e-3
eval_iters = 200

# Model hyperparameters
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0

# Device configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'