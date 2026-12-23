"""Measure how often the trained model writes a grammatically complete song.

Samples many songs at once from a bare SONG_START, using a batched key/value cache and
the same 128-character re-anchoring as web/engine.js, then scores each finished song
with gptlib's validate_song. The result is quoted in web/index.html.

    python scripts/structure_check.py --songs 64
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gptlib.data.tokenizer import CharTokenizer  # noqa: E402
from gptlib.evaluation.evaluate import extract_special_sequence, validate_song  # noqa: E402
from gptlib.evaluation.generate import load_model_and_tokenizer  # noqa: E402


class Cached:
    def __init__(self, model):
        self.m, self.cache, self.pos = model, None, 0
        self.w = [[torch.cat([getattr(h, a).weight for h in b.sa.heads])
                   for a in ("query", "key", "value")] for b in model.blocks]

    def forward(self, idx):
        m, (B, T) = self.m, idx.shape
        x = m.token_embedding_table(idx) + m.position_embedding_table.weight[self.pos:self.pos + T]
        new = []
        for i, b in enumerate(m.blocks):
            n = b.ln1(x)
            q, k, v = (F.linear(n, w).view(B, T, len(b.sa.heads), -1).transpose(1, 2)
                       for w in self.w[i])
            if self.cache:
                k, v = (torch.cat(p, 2) for p in zip(self.cache[i], (k, v)))
            new.append((k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=self.cache is None and T > 1)
            x = x + b.sa.proj(a.transpose(1, 2).reshape(B, T, -1))
            x = x + b.ffwd(b.ln2(x))
        self.cache, self.pos = new, self.pos + T
        return m.lm_head(m.ln_f(x[:, -1]))

    def restart(self):
        self.cache, self.pos = None, 0

    def keep(self, rows):
        self.cache = [(k[rows], v[rows]) for k, v in self.cache]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/gpt_checkpoint_best.pt")
    p.add_argument("--gpt-config", default="checkpoints/gpt_config.json")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--songs", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=2000)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=2024)
    a = p.parse_args()

    tok = CharTokenizer.load(f"{a.data_dir}/vocab.json", f"{a.data_dir}/placeholder_tag_map.json")
    model, _ = load_model_and_tokenizer(a.checkpoint, a.gpt_config, tok, "cpu")
    torch.manual_seed(a.seed)
    net, size = Cached(model), model.context_size
    ids = torch.full((a.songs, 1), tok.song_start_id)
    finished, logits = [], net.forward(ids)
    for _ in range(a.max_tokens):
        logits = logits / a.temperature
        logits[:, tok.unk_id] = float("-inf")
        logits[logits < logits.topk(a.top_k).values[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        ids = torch.cat([ids, nxt], 1)
        ended = nxt[:, 0] == tok.song_end_id
        if ended.any():
            finished += ids[ended].tolist()
            ids, nxt = ids[~ended], nxt[~ended]
            net.keep(~ended)
            if not len(ids):
                break
        if net.pos == size:
            net.restart()
            nxt = ids[:, -size // 2:]
        logits = net.forward(nxt)

    results = [validate_song(extract_special_sequence(s, tok.idx_to_char)) for s in finished]
    lengths = sorted(len(s) for s in finished)
    print(json.dumps({
        "sampled": a.songs, "finished": len(finished), "unfinished_at_limit": len(ids),
        "well_formed": sum(ok for ok, _ in results),
        "failures": Counter(r for ok, r in results if not ok),
        "median_length": lengths[len(lengths) // 2] if lengths else None,
    }, indent=2))


if __name__ == "__main__":
    main()
