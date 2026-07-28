"""The one test worth keeping from the original notebook's exploration cells: a direct
check that the causal mask actually prevents future tokens from leaking into earlier
positions' outputs. Everything else about Head/MultiHeadAttention/Block is exercised
indirectly through GPTLanguageModel, but this property is easy to get subtly wrong
(e.g. by scaling with the wrong dimension, or masking before instead of after the
matmul) and easy to verify directly, so it gets its own test.
"""
import torch

from gptlib.model.attention import Head, MultiHeadAttention
from gptlib.model.layers import Block, FeedForward


def test_shapes():
    torch.manual_seed(0)
    B, T, n_embd, n_head, context_size = 2, 16, 32, 4, 16
    head_size = n_embd // n_head

    x = torch.randn(B, T, n_embd)

    head = Head(n_embd, head_size, context_size, dropout=0.0)
    assert tuple(head(x).shape) == (B, T, head_size)

    mha = MultiHeadAttention(n_embd, n_head, head_size, context_size, dropout=0.0)
    assert tuple(mha(x).shape) == (B, T, n_embd)

    ff = FeedForward(n_embd, dropout=0.0)
    assert tuple(ff(x).shape) == (B, T, n_embd)

    block = Block(n_embd, n_head, context_size, dropout=0.0)
    assert tuple(block(x).shape) == (B, T, n_embd)


def test_causal_mask_blocks_future_leakage():
    n_embd, n_head, context_size = 32, 4, 16
    torch.manual_seed(0)
    block = Block(n_embd, n_head, context_size, dropout=0.0)
    block.eval()

    x = torch.randn(1, context_size, n_embd)
    out1 = block(x)

    midpoint = context_size // 2
    x2 = x.clone()
    x2[:, midpoint:, :] = torch.randn_like(x2[:, midpoint:, :])  # perturb only the second half
    out2 = block(x2)

    unaffected = torch.allclose(out1[:, :midpoint, :], out2[:, :midpoint, :], atol=1e-5)
    assert unaffected, "Causal mask is leaking future information into earlier positions"
