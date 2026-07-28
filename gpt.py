#!/usr/bin/env python3
"""Thin CLI wrapper -- all real logic lives in gptlib/. This file only exists so the
command shape is short and stable: `./gpt.py <command> ...`.

Examples:
    ./gpt.py preprocess --input data/raw_corpus.txt
    ./gpt.py tokenize
    ./gpt.py baseline
    ./gpt.py train --config configs/quickstart_config.json
    ./gpt.py evaluate
    ./gpt.py generate --artist "Johnny Cash" --temperature 0.8
    ./gpt.py finetune --artist "Dolly Parton"

Run `./gpt.py <command> --help` for the full flag list of any subcommand.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gptlib.cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
