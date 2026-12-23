"""Task 8 (part 1) -- artist-conditioned fine-tuning.

Fine-tunes a *copy* of a trained checkpoint on the subset of the corpus
attributed to one artist, so the base checkpoint stays available for
comparison. This is deliberately a short, low-LR run over a small subset --
the goal is to nudge style, not to re-learn from scratch -- and it warns
loudly if the subset is small enough that memorization (rather than style
transfer) is the likely outcome.
"""
import json
import math
from pathlib import Path

import torch

from ..model.gpt import build_model_from_config


def build_artist_subset(raw_text: str, tag_to_placeholder: dict, artist_name: str, tokenizer):
    marker = tag_to_placeholder["ARTIST_START"] + artist_name + tag_to_placeholder["ARTIST_END"]
    song_chunks = raw_text.split(tag_to_placeholder["SONG_START"])
    matched = [tag_to_placeholder["SONG_START"] + chunk for chunk in song_chunks if marker in chunk]
    print(f"Found {len(matched)} song(s) by '{artist_name}'")

    subset_text = "".join(matched)
    subset_ids = torch.tensor(tokenizer.encode(subset_text), dtype=torch.long)
    print(f"Artist subset: {len(subset_ids):,} tokens")
    return subset_ids


def _get_batch_from_tensor(data_tensor, batch_size, context_size, device):
    ix = torch.randint(len(data_tensor) - context_size, (batch_size,))
    x = torch.stack([data_tensor[i:i + context_size] for i in ix])
    y = torch.stack([data_tensor[i + 1:i + context_size + 1] for i in ix])
    return x.to(device), y.to(device)


def _get_lr(step, max_steps, base_lr, warmup_steps, min_lr_ratio=0.1):
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    min_lr = base_lr * min_lr_ratio
    return min_lr + (base_lr - min_lr) * cosine


def finetune_on_artist(base_checkpoint_path, config: dict, vocab_size: int, device,
                        artist_subset: torch.Tensor, artist_slug: str, out_dir,
                        steps=300, batch_size=32, context_size=None, base_lr=5e-5,
                        warmup_steps=20, grad_clip=1.0):
    context_size = context_size or config["context_size"]
    min_tokens_recommended = 20 * context_size
    if len(artist_subset) <= context_size + 1:
        raise ValueError(
            f"Artist subset ({len(artist_subset)} tokens) is smaller than context_size "
            f"({context_size}) -- can't form even one training window."
        )
    if len(artist_subset) < min_tokens_recommended:
        print(f"Warning: this is a small subset ({len(artist_subset)} tokens) relative to "
              f"context_size -- fine-tuning risks memorizing these exact songs rather than "
              "learning a generalizable style. Consider fewer steps / more dropout.")

    model = build_model_from_config(config, vocab_size, device)
    ckpt = torch.load(base_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    history = {"step": [], "loss": []}
    log_every = max(1, steps // 10)

    for step in range(steps):
        lr = _get_lr(step, steps, base_lr, warmup_steps=warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        xb, yb = _get_batch_from_tensor(artist_subset, batch_size, context_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if step % log_every == 0 or step == steps - 1:
            history["step"].append(step)
            history["loss"].append(loss.item())
            print(f"  step {step:4d}/{steps}  loss {loss.item():.4f}  lr {lr:.2e}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"gpt_finetuned_{artist_slug}.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "artist": artist_slug}, ckpt_path)
    print(f"Saved fine-tuned checkpoint -> {ckpt_path}")

    history_path = out_dir / f"finetune_{artist_slug}_losses.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return ckpt_path, history
