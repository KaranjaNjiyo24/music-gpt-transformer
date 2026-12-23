"""Export a trained checkpoint into the two files the browser showcase (web/) loads.

model.json    architecture, vocabulary, tag rules and a manifest of tensors
weights.bin   the tensors themselves: 2-D weights as int8 with one float32 scale per
              row, everything else (biases, layer norms) as plain float32

The tag-classification regexes are exported from preprocess.py rather than rewritten
in JavaScript, so the page's tokenizer demo cannot drift from the real pipeline.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .data import preprocess
from .data.tokenizer import CharTokenizer
from .model.gpt import count_parameters


def quantize_rows(w: np.ndarray):
    """Symmetric int8 quantization with one scale per row."""
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return scale.astype(np.float32), q


def collect_tensors(model):
    """Yield (name, tensor), with each layer's per-head Q/K/V stacked into one matrix."""
    yield "tok", model.token_embedding_table.weight
    yield "pos", model.position_embedding_table.weight
    for i, block in enumerate(model.blocks):
        for short, attr in (("q", "query"), ("k", "key"), ("v", "value")):
            yield f"{i}.{short}", torch.cat([getattr(h, attr).weight for h in block.sa.heads])
        up, down = block.ffwd.net[0], block.ffwd.net[2]
        for name, layer in (("proj", block.sa.proj), ("up", up), ("down", down),
                            ("ln1", block.ln1), ("ln2", block.ln2)):
            yield f"{i}.{name}.w", layer.weight
            yield f"{i}.{name}.b", layer.bias
    yield "ln_f.w", model.ln_f.weight
    yield "ln_f.b", model.ln_f.bias
    yield "head.w", model.lm_head.weight
    yield "head.b", model.lm_head.bias


def export_web_model(model, tokenizer: CharTokenizer, out_dir, checkpoint_info=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blob, manifest = bytearray(), {}
    for name, tensor in collect_tensors(model):
        a = tensor.detach().cpu().float().numpy()
        blob.extend(b"\0" * (-len(blob) % 4))  # float32 views need 4-byte alignment
        entry = {"shape": list(a.shape), "offset": len(blob)}
        if a.ndim == 2:
            scale, q = quantize_rows(a)
            entry["dtype"] = "int8"
            blob.extend(scale.astype("<f4").tobytes() + q.tobytes())
        else:
            entry["dtype"] = "float32"
            blob.extend(a.astype("<f4").tobytes())
        manifest[name] = entry

    sa = model.blocks[0].sa
    meta = {
        "config": {
            "n_embd": model.token_embedding_table.embedding_dim,
            "n_head": len(sa.heads),
            "n_layer": len(model.blocks),
            "context_size": model.context_size,
            "vocab_size": tokenizer.vocab_size,
        },
        "parameters": count_parameters(model),
        "checkpoint": checkpoint_info or {},
        "characters": tokenizer.characters,
        "unk_id": tokenizer.unk_id,
        "tags": tokenizer.placeholder_to_tag,
        "tag_rules": {
            "bracket": preprocess.BRACKET_TAG_RE.pattern,
            "repeat": preprocess.REPEAT_RE.pattern,
            "patterns": [[name, p.pattern] for name, p in preprocess.TAG_PATTERNS],
            "uncertain": preprocess.UNCERTAIN_RE.pattern,
            "name_like": preprocess.NAME_LIKE_RE.pattern,
        },
        "bytes": len(blob),
        "tensors": manifest,
    }
    (out_dir / "weights.bin").write_bytes(blob)
    (out_dir / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
