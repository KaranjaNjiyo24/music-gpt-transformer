"""Task 1 -- Preprocessing.

Turns a raw, scraped corpus (``Artist: ... / Song: ... / ---- / lyrics / ====``
blocks, with bracketed structural tags like ``[Verse 1]``) into a single
corpus string where:

1. Bracketed tag *variants* are normalized to one canonical category each
   (``[Verse 2: Dolly Parton]`` -> the same canonical tag as ``[verse]``).
2. Every song is wrapped with explicit document-boundary markers
   (SONG_START / ARTIST_START.. / TITLE_START.. / LYRICS_START / SONG_END)
   so training windows don't bleed one song into the next and generation
   has a learned signal for "stop, this song is done".
3. Every canonical tag (structural + boundary) is substituted for a
   single reserved Unicode Private-Use-Area character, so it occupies
   exactly one vocab slot once the char-level tokenizer is built --
   the same trick a real GPT tokenizer uses for special tokens like
   ``<|endoftext|>``.

This module is dataset-agnostic in one direction only: it *produces* the
placeholder scheme that data/tokenizer.py and the model consume. A corpus
with no ``Artist:``/``Song:`` headers at all (e.g. tinyshakespeare.txt) can
still be run through in ``mode="plain"``, which just wraps the whole file
as a single boundary-tagged "song" with no structural tags.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# --- Regexes for the compiled-file structure (header / song separators) ---
HEADER_RE = re.compile(
    r"^\s*Artist:\s*(?P<artist>.+?)\s*\n"
    r"Song:\s*(?P<title>.+?)\s*\n"
    r"-{4,}\s*\n"
    r"(?P<body>.*)",
    re.DOTALL,
)
SONG_SPLIT_RE = re.compile(r"\n\s*={10,}\s*\n")

# Bracketed structural tag, single line, e.g. [Verse 1], [Chorus: Dolly Parton], [Pre-Chorus]
BRACKET_TAG_RE = re.compile(r"\[([^\[\]\n]{1,60})\]")

# --- Canonical tag categories, checked in priority order (most specific first) ---
TAG_PATTERNS = [
    ("PRECHORUS", re.compile(r"pre[\s\-]*chorus")),
    ("POSTCHORUS", re.compile(r"post[\s\-]*chorus")),
    ("CHORUS", re.compile(r"chorus")),
    ("VERSE", re.compile(r"verse")),
    ("BRIDGE", re.compile(r"bridge")),
    ("HOOK", re.compile(r"hook")),
    ("REFRAIN", re.compile(r"refrain")),
    ("INTRO", re.compile(r"intro")),
    ("OUTRO", re.compile(r"outro")),
    ("INTERLUDE", re.compile(r"interlude")),
    # 'tag'/'coda' = a short repeated closing phrase -- musically an ending, folds in near OUTRO
    ("CODA", re.compile(r"\bcoda\b|\btag\b")),
    # vocal techniques that aren't a section name and aren't spoken word either
    ("VOCALIZATION", re.compile(r"yodel|scat\b|humming|ad[\s\-]?lib")),
    ("INSTRUMENTAL", re.compile(
        r"instrumental|solo\b|guitar|piano|harmonica|fiddle|banjo|whistling|"
        r"steel|dobro|\bstrings\b|mandolin|handclap|\bclaps?\b|drum|organ"
    )),
    ("SPOKEN", re.compile(r"spoken|talking|monologue|dialogue")),
    ("BREAKDOWN", re.compile(r"breakdown|\bbreak\b")),
]

# [x2], [2x], [x3], [repeat] -- not a section, a "repeat the previous bit" cue
REPEAT_RE = re.compile(r"^(x\s?\d+|\d+\s?x|repeat(\s*x?\s*\d*)?)$")

# Scraper flagged something it couldn't parse -- a data-quality marker, not structure
UNCERTAIN_RE = re.compile(r"^\?+$|incomprehensible|inaudible|unintelligible")

# Named speaker / duet-vocalist attribution, e.g. [Dolly], [Both], [Ryan Adams]
# Requires Title Case and >=2 letters per word, so stray single letters ('h', 'a')
# and generic lowercase phrases ('for love') don't get swept in here by accident.
NAME_LIKE_RE = re.compile(r"^(?:[A-Z][a-zA-Z.'-]*)(?:\s+[A-Z][a-zA-Z.'-]*){0,3}$")

# --- Reserved placeholder scheme (Unicode Private Use Area) ---
STRUCT_TAGS = [
    "VERSE", "CHORUS", "PRECHORUS", "POSTCHORUS", "BRIDGE", "HOOK", "REFRAIN",
    "INTRO", "OUTRO", "INTERLUDE", "INSTRUMENTAL", "SPOKEN", "BREAKDOWN",
    "CODA", "VOCALIZATION", "REPEAT", "UNCERTAIN", "NAMED_SPEAKER", "OTHER",
]
BOUNDARY_TAGS = [
    "SONG_START", "SONG_END",
    "ARTIST_START", "ARTIST_END",
    "TITLE_START", "TITLE_END",
    "LYRICS_START",
]
ALL_RESERVED = STRUCT_TAGS + BOUNDARY_TAGS

PLACEHOLDER_TO_TAG: Dict[str, str] = {chr(0xE000 + i): tag for i, tag in enumerate(ALL_RESERVED)}
TAG_TO_PLACEHOLDER: Dict[str, str] = {tag: ph for ph, tag in PLACEHOLDER_TO_TAG.items()}

# Tags that mark document/metadata boundaries rather than song structure --
# used downstream (evaluation, generation) to separate "grammar" from "content".
BOUNDARY_ORDER = ["ARTIST_START", "ARTIST_END", "TITLE_START", "TITLE_END", "LYRICS_START"]
NON_STRUCTURAL_TAGS = {"SONG_START", "SONG_END"} | set(BOUNDARY_ORDER)
STRUCTURAL_TAGS = set(PLACEHOLDER_TO_TAG.values()) - NON_STRUCTURAL_TAGS


def classify_tag(raw_tag_content: str) -> str:
    """Map a raw bracket-tag's inner text (e.g. 'Verse 2: Dolly Parton') to one canonical name."""
    original = raw_tag_content.strip()
    content = original.lower()

    if REPEAT_RE.match(content):
        return "REPEAT"

    for name, pattern in TAG_PATTERNS:
        if pattern.search(content):
            return name

    if UNCERTAIN_RE.search(content) or content.endswith("?"):
        return "UNCERTAIN"

    if content in {"both", "all"} or NAME_LIKE_RE.match(original):
        return "NAMED_SPEAKER"

    return "OTHER"


def substitute_structural_tags(body: str) -> str:
    """Replace every bracketed structural tag in a lyrics body with its canonical placeholder."""
    def _replace(match):
        canonical = classify_tag(match.group(1))
        return TAG_TO_PLACEHOLDER[canonical]
    return BRACKET_TAG_RE.sub(_replace, body)


def build_song_record(artist: str, title: str, body: str) -> str:
    """Wrap one song's (artist, title, lyrics body) into the final boundary-tagged record.

    Artist/title stay as literal text (names vary too much to make each one a
    single token) but are fenced with placeholder markers so the model can
    learn where metadata ends and lyrics begin -- this also sets up
    artist-conditioned generation: prompt with SONG_START + ARTIST_START +
    "Toby Keith" + ARTIST_END + ...
    """
    body_clean = substitute_structural_tags(body).strip()
    return (
        f"{TAG_TO_PLACEHOLDER['SONG_START']}"
        f"{TAG_TO_PLACEHOLDER['ARTIST_START']}{artist.strip()}{TAG_TO_PLACEHOLDER['ARTIST_END']}"
        f"{TAG_TO_PLACEHOLDER['TITLE_START']}{title.strip()}{TAG_TO_PLACEHOLDER['TITLE_END']}"
        f"{TAG_TO_PLACEHOLDER['LYRICS_START']}"
        f"{body_clean}"
        f"{TAG_TO_PLACEHOLDER['SONG_END']}"
    )


def humanize(s: str, placeholder_to_tag: Dict[str, str] = None) -> str:
    """Render placeholder chars as readable <TAG> markers, for printing/debugging."""
    placeholder_to_tag = placeholder_to_tag or PLACEHOLDER_TO_TAG
    for ph, tag in placeholder_to_tag.items():
        s = s.replace(ph, f"<{tag}>")
    return s


@dataclass
class PreprocessStats:
    n_song_blocks: int = 0
    n_processed: int = 0
    n_skipped: int = 0
    corpus_chars: int = 0
    raw_tag_counts: Counter = field(default_factory=Counter)


def preprocess_lyrics_corpus(raw_text: str) -> Tuple[str, PreprocessStats]:
    """Full Task-1 pipeline over an ``Artist:``/``Song:``-delimited compiled corpus."""
    stats = PreprocessStats()
    stats.raw_tag_counts = Counter(t.strip().lower() for t in BRACKET_TAG_RE.findall(raw_text))

    song_blocks = SONG_SPLIT_RE.split(raw_text.strip())
    stats.n_song_blocks = len(song_blocks)

    processed_songs: List[str] = []
    for block in song_blocks:
        block = block.strip()
        if not block:
            continue
        m = HEADER_RE.match(block)
        if not m:
            stats.n_skipped += 1
            continue
        processed_songs.append(
            build_song_record(m.group("artist"), m.group("title"), m.group("body"))
        )
    stats.n_processed = len(processed_songs)

    final_corpus = "\n".join(processed_songs)
    stats.corpus_chars = len(final_corpus)
    return final_corpus, stats


def preprocess_plain_corpus(raw_text: str) -> Tuple[str, PreprocessStats]:
    """Fallback for corpora with no Artist:/Song: headers (e.g. tinyshakespeare.txt).

    Wraps the whole file as a single boundary-tagged "song" with an empty
    artist/title and no structural tags, so the exact same tokenizer/model/
    training code path works on a plain corpus too.
    """
    stats = PreprocessStats(n_song_blocks=1, n_processed=1, n_skipped=0)
    record = build_song_record(artist="", title="", body=raw_text.strip())
    stats.corpus_chars = len(record)
    return record, stats


def run_preprocess(input_path, output_path, tag_map_path, mode: str = "lyrics") -> PreprocessStats:
    """CLI-callable entry point: read raw text, preprocess, write outputs."""
    import json

    raw_text = Path(input_path).read_text(encoding="utf-8").replace("\r\n", "\n")

    if mode == "plain":
        final_corpus, stats = preprocess_plain_corpus(raw_text)
    else:
        final_corpus, stats = preprocess_lyrics_corpus(raw_text)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(final_corpus, encoding="utf-8")

    Path(tag_map_path).parent.mkdir(parents=True, exist_ok=True)
    with open(tag_map_path, "w", encoding="utf-8") as f:
        json.dump(PLACEHOLDER_TO_TAG, f, ensure_ascii=False, indent=2)

    leftover = BRACKET_TAG_RE.findall(final_corpus)
    if leftover:
        stats.raw_tag_counts["__leftover_after_substitution__"] = len(leftover)

    return stats
