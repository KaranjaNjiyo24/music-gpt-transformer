"""Small shared utilities used across the cli/, data/, training/ and evaluation/
subpackages. Kept deliberately tiny -- this is not a framework, just the few
things that would otherwise be copy-pasted in every module (as they were,
repeatedly, in the original notebook).
"""
from pathlib import Path

import torch


def log(*args):
    """Thin wrapper around print so CLI output can be redirected/silenced in one place."""
    print(*args)


def get_device(prefer: str = "auto") -> torch.device:
    """Resolve the torch device to use.

    prefer: "auto" (cuda if available else cpu), "cpu", or "cuda".
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    if seed is not None:
        torch.manual_seed(seed)


def read_text(path) -> str:
    """Read a text file as UTF-8, normalizing Windows line endings."""
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
