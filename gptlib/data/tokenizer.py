"""Task 2 -- Tokenization.

A character-level vocabulary, built over the *preprocessed* corpus (i.e.
after Task 1 has already substituted every structural/boundary tag for a
single reserved placeholder character). Two things this module is
deliberately careful about, both in service of the same goal -- a model
that reproduces reserved tags where they belong and nowhere else:

1. **Special tokens are tracked explicitly, not just "some of the chars
   that happen to be in the vocab".** ``CharTokenizer.special_ids`` is a
   first-class set the rest of the codebase (training diagnostics, and
   ``GPTLanguageModel.generate``'s ``suppress_ids``/``stop_id`` options)
   can use, instead of re-deriving it from a Unicode code-point range
   scattered across several modules.
2. **Frequency sanity check.** If a reserved tag has too few occurrences
   in the training data its embedding will be effectively untrained,
   which is exactly what causes a model to "spit out" a special token
   in the wrong place at generation time -- it never learned when the
   token belongs. ``CharTokenizer.check_special_token_frequencies``
   surfaces this at data-prep time instead of discovering it three hours
   into a training run.
"""
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .preprocess import PLACEHOLDER_TO_TAG, TAG_TO_PLACEHOLDER

MIN_CHAR_FREQ_DEFAULT = 10
UNK_CHAR = "\ufffd"  # Unicode replacement character -- catch-all for rare/unseen chars


class CharTokenizer:
    """Character-level tokenizer with an explicit special/reserved-token registry."""

    def __init__(self):
        self.characters: List[str] = []
        self.char_to_idx: Dict[str, int] = {}
        self.idx_to_char: Dict[int, str] = {}
        self.unk_char: str = UNK_CHAR
        self.unk_id: Optional[int] = None
        self.min_char_freq: int = MIN_CHAR_FREQ_DEFAULT
        self.placeholder_to_tag: Dict[str, str] = dict(PLACEHOLDER_TO_TAG)
        self.tag_to_placeholder: Dict[str, str] = dict(TAG_TO_PLACEHOLDER)

    # ------------------------------------------------------------------ #
    # Building
    # ------------------------------------------------------------------ #
    @classmethod
    def build(cls, text: str, min_char_freq: int = MIN_CHAR_FREQ_DEFAULT) -> "CharTokenizer":
        tok = cls()
        tok.min_char_freq = min_char_freq

        char_freq = Counter(text)
        rare_chars = {ch for ch, c in char_freq.items() if c < min_char_freq and ch != UNK_CHAR}
        characters = sorted((set(text) - rare_chars) | {UNK_CHAR})

        tok.characters = characters
        tok.char_to_idx = {ch: i for i, ch in enumerate(characters)}
        tok.idx_to_char = {i: ch for i, ch in enumerate(characters)}
        tok.unk_id = tok.char_to_idx[UNK_CHAR]

        missing = [tag for ph, tag in PLACEHOLDER_TO_TAG.items() if ph not in tok.char_to_idx]
        if missing:
            print(
                f"Warning: {len(missing)} reserved tag(s) did not survive vocab building "
                f"(freq < {min_char_freq}) and will fall back to UNK: {missing}. "
                "This usually means the corpus is too small/thin for this tag -- "
                "consider lowering --min-char-freq."
            )
        return tok

    # ------------------------------------------------------------------ #
    # Encode / decode
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    @property
    def special_ids(self) -> set:
        """Token ids for every reserved structural/boundary tag present in this vocab."""
        return {
            self.char_to_idx[ph]
            for ph in self.placeholder_to_tag
            if ph in self.char_to_idx
        }

    @property
    def song_start_id(self) -> int:
        ph = self.tag_to_placeholder["SONG_START"]
        return self.char_to_idx[ph]

    @property
    def song_end_id(self) -> int:
        ph = self.tag_to_placeholder["SONG_END"]
        return self.char_to_idx[ph]

    def sanitize_user_text(self, text: str) -> str:
        """Strip any reserved placeholder characters out of user-supplied text (e.g. an
        ``--artist``/``--title`` CLI argument) before it's spliced into a prompt. This is
        the "allowed_special" boundary from the tokenizer design: literal control
        characters should never enter the token stream except where *this* code puts
        them deliberately.
        """
        for ph in self.placeholder_to_tag:
            text = text.replace(ph, "")
        return text

    def encode(self, s: str) -> List[int]:
        return [self.char_to_idx.get(ch, self.unk_id) for ch in s]

    def decode(self, ids: Iterable[int], mode: str = "raw") -> str:
        """mode: 'raw' (literal placeholder chars), 'tagged' (<TAG> form), or
        'clean' (special/reserved tokens stripped entirely, plain text only)."""
        text = "".join(self.idx_to_char[i] for i in ids)
        if mode == "raw":
            return text
        if mode == "tagged":
            for ph, tag in self.placeholder_to_tag.items():
                text = text.replace(ph, f"<{tag}>")
            return text
        if mode == "clean":
            for ph in self.placeholder_to_tag:
                text = text.replace(ph, "")
            return text
        raise ValueError(f"Unknown decode mode {mode!r}, expected raw/tagged/clean")

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def check_special_token_frequencies(self, ids) -> Dict[str, int]:
        """Count occurrences of each reserved tag across an encoded corpus (a list/tensor
        of ids) and warn about any with suspiciously low counts. Low counts mean an
        under-trained embedding for that token, which is a common root cause of a model
        emitting reserved tokens in implausible positions."""
        import torch  # local import: keep this module importable without torch installed

        if isinstance(ids, torch.Tensor):
            ids_list = ids.tolist()
        else:
            ids_list = list(ids)

        id_to_tag = {
            self.char_to_idx[ph]: tag
            for ph, tag in self.placeholder_to_tag.items()
            if ph in self.char_to_idx
        }
        counts = Counter(idx for idx in ids_list if idx in id_to_tag)
        result = {tag: counts.get(tid, 0) for tid, tag in id_to_tag.items()}

        for tag, freq in result.items():
            if freq == 0:
                print(f"  WARNING: special token <{tag}> has 0 occurrences in this corpus! "
                      "Its embedding will never be trained -- expect erratic behavior if "
                      "the model ever emits it.")
            elif freq < 50:
                print(f"  WARNING: special token <{tag}> only occurs {freq} times -- "
                      "its embedding will be weakly trained.")
        return result

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "characters": self.characters,
                    "unk_char": self.unk_char,
                    "min_char_freq": self.min_char_freq,
                },
                f, ensure_ascii=False, indent=2,
            )

    @classmethod
    def load(cls, path, tag_map_path=None) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        tok = cls()
        tok.characters = meta["characters"]
        tok.unk_char = meta["unk_char"]
        tok.min_char_freq = meta.get("min_char_freq", MIN_CHAR_FREQ_DEFAULT)
        tok.char_to_idx = {ch: i for i, ch in enumerate(tok.characters)}
        tok.idx_to_char = {i: ch for i, ch in enumerate(tok.characters)}
        tok.unk_id = tok.char_to_idx[tok.unk_char]

        if tag_map_path is not None and Path(tag_map_path).exists():
            with open(tag_map_path, encoding="utf-8") as f:
                tok.placeholder_to_tag = json.load(f)
            tok.tag_to_placeholder = {tag: ph for ph, tag in tok.placeholder_to_tag.items()}
        return tok
