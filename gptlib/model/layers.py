from torch import nn

from .attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Position-wise MLP: expand 4x, non-linearity, project back down to n_embd."""

    def __init__(self, n_embd, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd * 4),
            nn.ReLU(),
            nn.Linear(n_embd * 4, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: pre-norm self-attention, then pre-norm feed-forward, both with
    residual connections."""

    def __init__(self, n_embd, n_head, context_size, dropout=0.2):
        super().__init__()
        head_size = n_embd // n_head
        assert head_size * n_head == n_embd, "n_embd must be divisible by n_head"
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, context_size, dropout=dropout)
        self.ffwd = FeedForward(n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
