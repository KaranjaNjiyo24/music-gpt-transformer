import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Block


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, context_size, n_head, n_layer, dropout=0.2):
        super().__init__()
        self.context_size = context_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(context_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, context_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # GPT-2 style init: small std keeps early activations/gradients from exploding
        # in deeper stacks than a 4-6 layer prototype needs to worry about.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.context_size, f"sequence length {T} exceeds context_size {self.context_size}"

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 suppress_ids=None, stop_id=None):
        """Autoregressively sample ``max_new_tokens`` new tokens.

        suppress_ids: an iterable of token ids to mask out of every step's logits
            before sampling (e.g. the UNK id, or a SONG_START id mid-generation
            so the model can't open a second song inside one call). This is the
            generation-time half of "don't let the model spit out a special
            token where it doesn't belong" -- the training-time half is making
            sure every special token is well-represented in the training data
            (see CharTokenizer.check_special_token_frequencies).
        stop_id: if given, generation stops as soon as this id is produced
            (e.g. the SONG_END id, for "generate exactly one song").
        """
        suppress = None
        if suppress_ids:
            suppress = torch.tensor(sorted(set(suppress_ids)), device=idx.device, dtype=torch.long)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if suppress is not None:
                logits[:, suppress] = float("-inf")

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            if stop_id is not None and idx.shape[0] == 1 and idx_next.item() == stop_id:
                break
        return idx


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_config(config: dict, vocab_size: int, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**config, "vocab_size": vocab_size}, f, indent=2)


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_model_from_config(config: dict, vocab_size: int, device) -> GPTLanguageModel:
    config = dict(config)
    config.pop("vocab_size", None)
    model = GPTLanguageModel(vocab_size=vocab_size, **config).to(device)
    return model
