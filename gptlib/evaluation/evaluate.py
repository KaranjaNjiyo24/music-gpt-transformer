"""Task 7 -- Evaluation.

Three angles, because loss alone won't say whether the model learned *song
structure* specifically -- the entire point of the placeholder-token scheme:

1. Loss / perplexity, and how that compares to the bigram baseline.
2. Qualitative samples at a few temperatures (left to generate.py / the CLI).
3. An automated song-grammar validator: parse the sequence of structural/
   boundary placeholders out of a generation and check it against the shape
   every real song was forced into during preprocessing (SONG_START ->
   ARTIST -> TITLE -> LYRICS -> structural tags -> SONG_END), plus a
   comparison of how often the model uses VERSE/CHORUS/BRIDGE/etc. versus
   the real corpus.
"""
import math
from collections import Counter
from typing import List, Tuple

from ..data.preprocess import BOUNDARY_ORDER, PLACEHOLDER_TO_TAG, STRUCTURAL_TAGS


def perplexity(loss: float) -> float:
    return math.exp(loss)


def compare_to_baseline(bigram_history: dict, gpt_history: dict) -> dict:
    bigram_train, bigram_val = bigram_history["train_loss"][-1], bigram_history["val_loss"][-1]
    best_step_idx = gpt_history["val_loss"].index(min(gpt_history["val_loss"]))
    gpt_train, gpt_val = gpt_history["train_loss"][best_step_idx], gpt_history["val_loss"][best_step_idx]
    return {
        "bigram": {"train_loss": bigram_train, "val_loss": bigram_val,
                   "train_ppl": perplexity(bigram_train), "val_ppl": perplexity(bigram_val)},
        "transformer": {"train_loss": gpt_train, "val_loss": gpt_val,
                         "train_ppl": perplexity(gpt_train), "val_ppl": perplexity(gpt_val)},
    }


def extract_special_sequence(ids: List[int], idx_to_char: dict) -> List[str]:
    """Pull out just the structural/boundary placeholder tokens, in order, dropping
    ordinary text."""
    return [PLACEHOLDER_TO_TAG[idx_to_char[i]] for i in ids if idx_to_char[i] in PLACEHOLDER_TO_TAG]


def split_into_songs(tag_seq: List[str]) -> List[List[str]]:
    songs, current = [], []
    for tag in tag_seq:
        if tag == "SONG_START" and current:
            songs.append(current)
            current = [tag]
        else:
            current.append(tag)
    if current:
        songs.append(current)
    return songs


def validate_song(tags: List[str]) -> Tuple[bool, str]:
    """Check one song's placeholder sequence against the expected song shape.
    Returns (is_ok, reason)."""
    if not tags or tags[0] != "SONG_START":
        return False, "missing SONG_START"
    i = 1
    for expected in BOUNDARY_ORDER:
        got = tags[i] if i < len(tags) else "<end>"
        if got != expected:
            return False, f"expected {expected} at position {i}, got {got}"
        i += 1
    body = tags[i:]
    if not body:
        return False, "nothing after LYRICS_START"
    if body[-1] != "SONG_END":
        return False, "missing SONG_END"
    structural_body = body[:-1]
    if "SONG_START" in structural_body:
        return False, "nested SONG_START before SONG_END"
    if not any(t in STRUCTURAL_TAGS for t in structural_body):
        return False, "no VERSE/CHORUS/etc. tags before SONG_END"
    return True, "ok"


def evaluate_structure(model, tokenizer, device, n_tokens=3000, temperature=0.9, top_k=40, seed=2024):
    """Generate a batch of tokens, split into songs, validate each complete song's
    placeholder grammar, and return a summary dict."""
    import torch

    if seed is not None:
        torch.manual_seed(seed)

    start_idx = torch.tensor([[tokenizer.song_start_id]], dtype=torch.long, device=device)
    generated_ids = model.generate(
        start_idx, max_new_tokens=n_tokens, temperature=temperature, top_k=top_k,
        suppress_ids={tokenizer.unk_id},
    )[0].tolist()

    tag_seq = extract_special_sequence(generated_ids, tokenizer.idx_to_char)
    songs = split_into_songs(tag_seq)

    # the last segment may be cut off mid-song by max_new_tokens -- exclude it from scoring
    complete_songs = songs[:-1] if len(songs) > 1 else songs
    results = []
    for song in complete_songs:
        ok, reason = validate_song(song)
        results.append({"ok": ok, "reason": reason, "tags": song})

    n_pass = sum(1 for r in results if r["ok"])
    return {
        "n_songs_generated": len(songs),
        "n_complete_songs_scored": len(results),
        "n_pass": n_pass,
        "pass_rate": (n_pass / len(results)) if results else None,
        "songs": results,
        "generated_ids": generated_ids,
        "tag_sequence": tag_seq,
    }


def structural_tag_usage(data_ids, tokenizer, generated_tag_seq: List[str]) -> dict:
    """Compare how often each structural tag (VERSE/CHORUS/...) appears in the real
    corpus versus in a generated sample."""
    import torch

    if isinstance(data_ids, torch.Tensor):
        data_ids = data_ids.tolist()

    id_to_tag = {
        tokenizer.char_to_idx[ph]: tag
        for ph, tag in tokenizer.placeholder_to_tag.items()
        if ph in tokenizer.char_to_idx
    }
    reserved_ids = set(id_to_tag.keys())
    real_tag_counts = Counter(id_to_tag[i] for i in data_ids if i in reserved_ids)
    gen_tag_counts = Counter(t for t in generated_tag_seq if t in STRUCTURAL_TAGS)

    tags = sorted(STRUCTURAL_TAGS, key=lambda t: -real_tag_counts.get(t, 0))
    real_total = sum(real_tag_counts.get(t, 0) for t in tags) or 1
    gen_total = sum(gen_tag_counts.get(t, 0) for t in tags) or 1
    return {
        "tags": tags,
        "real_pct": [100 * real_tag_counts.get(t, 0) / real_total for t in tags],
        "gen_pct": [100 * gen_tag_counts.get(t, 0) / gen_total for t in tags],
    }
