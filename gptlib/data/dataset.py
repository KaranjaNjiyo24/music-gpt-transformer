"""Token tensor loading, boundary-aware train/val split, and batching.

The split point is snapped to the nearest SONG_START so a song is never cut
in half across the train/val boundary, and batching offers two samplers:
a plain uniform-random window, and one that always starts exactly on a
SONG_START token so the model regularly sees the ARTIST/TITLE/LYRICS
preamble it's supposed to produce at the start of generation.
"""
from pathlib import Path

import torch


def encode_corpus_to_tensor(text: str, tokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def save_token_tensor(data: torch.Tensor, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def load_token_tensor(path) -> torch.Tensor:
    return torch.load(path, weights_only=True)


def song_length_stats(data: torch.Tensor, song_start_id: int) -> dict:
    """Percentiles of song length (in characters/tokens) -- useful for sizing context_size."""
    song_start_positions = (data == song_start_id).nonzero(as_tuple=True)[0]
    if len(song_start_positions) < 2:
        return {}
    song_lengths = torch.diff(song_start_positions, append=torch.tensor([len(data)])).float()
    stats = {"n_songs": len(song_lengths), "max": song_lengths.max().item()}
    for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]:
        stats[f"p{int(p * 100)}"] = torch.quantile(song_lengths, p).item()
    return stats


def boundary_aware_split(data: torch.Tensor, song_start_id: int, val_frac: float = 0.1):
    """Split a token tensor into train/val, snapping the split point to the nearest
    SONG_START so no song straddles the boundary."""
    song_start_positions = (data == song_start_id).nonzero(as_tuple=True)[0]
    if len(song_start_positions) == 0:
        split_idx = int(len(data) * (1 - val_frac))
    else:
        target_split_point = int(len(data) * (1 - val_frac))
        insert_idx = torch.searchsorted(song_start_positions, torch.tensor(target_split_point))
        insert_idx = min(insert_idx.item(), len(song_start_positions) - 1)
        split_idx = song_start_positions[insert_idx].item()

    train_data = data[:split_idx]
    val_data = data[split_idx:]
    return train_data, val_data, split_idx


class Dataset:
    """Bundles train/val tensors plus the two batch samplers used during training."""

    def __init__(self, train_data: torch.Tensor, val_data: torch.Tensor, song_start_id: int,
                 device: torch.device):
        self.train_data = train_data
        self.val_data = val_data
        self.device = device
        self.train_song_starts = (train_data == song_start_id).nonzero(as_tuple=True)[0]

    @classmethod
    def from_token_tensor(cls, data: torch.Tensor, song_start_id: int, device: torch.device,
                           val_frac: float = 0.1) -> "Dataset":
        train_data, val_data, _ = boundary_aware_split(data, song_start_id, val_frac=val_frac)
        return cls(train_data, val_data, song_start_id, device)

    def get_batch(self, split: str, batch_size: int, context_size: int):
        data_split = self.train_data if split == "train" else self.val_data
        if len(data_split) <= context_size:
            raise ValueError(
                f"{split} split ({len(data_split)} tokens) is smaller than context_size "
                f"({context_size}); use a smaller context_size or a bigger corpus/val_frac."
            )
        ix = torch.randint(len(data_split) - context_size, (batch_size,))
        x = torch.stack([data_split[i:i + context_size] for i in ix])
        y = torch.stack([data_split[i + 1:i + context_size + 1] for i in ix])
        return x.to(self.device), y.to(self.device)

    def get_batch_boundary_aligned(self, batch_size: int, context_size: int):
        """Sample training windows that start exactly on a SONG_START token."""
        if len(self.train_song_starts) == 0:
            return self.get_batch("train", batch_size, context_size)
        ix = self.train_song_starts[torch.randint(len(self.train_song_starts), (batch_size,))]
        ix = torch.clamp(ix, max=len(self.train_data) - context_size - 1)
        x = torch.stack([self.train_data[i:i + context_size] for i in ix])
        y = torch.stack([self.train_data[i + 1:i + context_size + 1] for i in ix])
        return x.to(self.device), y.to(self.device)

    def get_training_batch(self, batch_size: int, context_size: int, boundary_aligned_frac: float):
        if torch.rand(1).item() < boundary_aligned_frac:
            return self.get_batch_boundary_aligned(batch_size, context_size)
        return self.get_batch("train", batch_size, context_size)
