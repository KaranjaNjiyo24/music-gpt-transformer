"""Centralizes where every pipeline artifact lives, so every subcommand agrees on
the same layout without repeating path-joining logic. Mirrors the DATA_DIR-based
layout used throughout the original notebook, generalized into two roots:

data/            raw + preprocessed corpus, vocab, tag map, cached token tensor
checkpoints/     model config, checkpoints, loss histories
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    data_dir: Path
    checkpoints_dir: Path

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.checkpoints_dir = Path(self.checkpoints_dir)

    # --- data/ ---
    @property
    def preprocessed_txt(self):
        return self.data_dir / "corpus_preprocessed.txt"

    @property
    def tag_map_json(self):
        return self.data_dir / "placeholder_tag_map.json"

    @property
    def vocab_json(self):
        return self.data_dir / "vocab.json"

    @property
    def token_ids_pt(self):
        return self.data_dir / "token_ids.pt"

    # --- checkpoints/ ---
    @property
    def gpt_config_json(self):
        return self.checkpoints_dir / "gpt_config.json"

    @property
    def gpt_checkpoint_best(self):
        return self.checkpoints_dir / "gpt_checkpoint_best.pt"

    @property
    def gpt_checkpoint_latest(self):
        return self.checkpoints_dir / "gpt_checkpoint_latest.pt"

    @property
    def gpt_losses_json(self):
        return self.checkpoints_dir / "gpt_training_losses.json"

    @property
    def bigram_checkpoint(self):
        return self.checkpoints_dir / "bigram_checkpoint.pt"

    @property
    def bigram_losses_json(self):
        return self.checkpoints_dir / "bigram_baseline_losses.json"

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--data-dir", type=str, default="data",
                             help="Directory with the corpus, vocab, and cached token tensor (default: data)")
        parser.add_argument("--checkpoints-dir", type=str, default="checkpoints",
                             help="Directory with model config, checkpoints, and loss histories "
                                  "(default: checkpoints)")

    @classmethod
    def from_args(cls, args) -> "Paths":
        return cls(data_dir=args.data_dir, checkpoints_dir=args.checkpoints_dir)
