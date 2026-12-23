"""Task 8 (part 2) -- generation.

The one design point worth calling out: **by default, nothing the user sees
contains a raw reserved token.** The reserved placeholder characters
(SONG_START, ARTIST_START, VERSE, ...) are exactly what let the model learn
song structure, and they show up in every training example -- so the model
*should* produce them internally. What it shouldn't do is hand them back to
someone who just asked for a song. This module is where that boundary lives:

* ``output_mode="clean"`` (the CLI default) -- ``format_clean_song`` parses out
  artist/title/lyrics and strips every remaining structural tag, so the
  output reads like a normal lyric sheet.
* ``output_mode="tagged"`` -- keeps the tags but renders them as readable
  ``<VERSE>``/``<CHORUS>`` markers, for inspecting song structure.
* ``output_mode="raw"`` -- the literal placeholder characters, for debugging
  the tokenizer/model directly.

Two more safety nets, both applied at sampling time via
``GPTLanguageModel.generate``'s ``suppress_ids``:

* The UNK token is suppressed by default (``--allow-unk`` turns this off) --
  there's never a good reason for generated output to contain the
  replacement character.
* ``--stop-at-song-end`` truncates generation the moment a SONG_END token is
  produced, instead of letting it run on into a second, partial song.
"""
from pathlib import Path

import torch

from ..model.gpt import build_model_from_config, load_config


def build_prompt_ids(tokenizer, artist=None, title=None):
    """Build the forced prefix handed to the model before it starts sampling.

    Fields are seeded in order -- SONG_START, then ARTIST, then TITLE, then
    LYRICS_START -- and the *first* field you leave blank ends the forced
    prefix right there. Whatever comes after that point (including the rest
    of that same field) is left entirely to the model: leave out --artist
    and it writes its own artist name (and its own closing ARTIST_END,
    title, etc.) exactly as it learned to from every training example.
    Providing --title without --artist isn't supported for exactly this
    reason: the artist field is left blank *first*, so it's already handed
    control to the model before a forced title would ever come into play.
    """
    tag_to_placeholder = tokenizer.tag_to_placeholder
    prompt = tag_to_placeholder["SONG_START"] + tag_to_placeholder["ARTIST_START"]
    if not artist:
        return tokenizer.encode(prompt)

    prompt += (
        tokenizer.sanitize_user_text(artist)
        + tag_to_placeholder["ARTIST_END"]
        + tag_to_placeholder["TITLE_START"]
    )
    if not title:
        return tokenizer.encode(prompt)

    prompt += tokenizer.sanitize_user_text(title) + tag_to_placeholder["TITLE_END"] + tag_to_placeholder["LYRICS_START"]
    return tokenizer.encode(prompt)


def artist_song_count(raw_text: str, tokenizer, artist_name: str) -> int:
    marker = tokenizer.tag_to_placeholder["ARTIST_START"] + artist_name + tokenizer.tag_to_placeholder["ARTIST_END"]
    return raw_text.count(marker)


def format_clean_song(text: str, tokenizer) -> str:
    """Turn a raw decoded generation (placeholder tokens still in it) into a plain
    Artist / Title / Lyrics display: every structural tag stripped, output truncated
    at the first complete song rather than bleeding into whatever comes next."""
    tag_to_placeholder = tokenizer.tag_to_placeholder
    placeholder_to_tag = tokenizer.placeholder_to_tag

    song_end = tag_to_placeholder["SONG_END"]
    if song_end in text:
        text = text[:text.index(song_end)]  # don't show anything past the first SONG_END

    def extract_between(s, start_tok, end_tok):
        if start_tok not in s:
            return ""
        start = s.index(start_tok) + len(start_tok)
        end = s.find(end_tok, start)
        return s[start:end] if end != -1 else s[start:]

    artist = extract_between(text, tag_to_placeholder["ARTIST_START"], tag_to_placeholder["ARTIST_END"]).strip()
    title = extract_between(text, tag_to_placeholder["TITLE_START"], tag_to_placeholder["TITLE_END"]).strip()

    lyrics_start = tag_to_placeholder["LYRICS_START"]
    lyrics_raw = text[text.index(lyrics_start) + len(lyrics_start):] if lyrics_start in text else text

    # plain unbroken lyric text -- strip every remaining structural tag (VERSE, CHORUS, etc.)
    for ph in placeholder_to_tag:
        lyrics_raw = lyrics_raw.replace(ph, "")
    lyrics = "\n".join(line.strip() for line in lyrics_raw.splitlines() if line.strip())

    return f"{artist or '(unknown artist)'}\n{title or '(untitled)'}\n\n{lyrics}"


def load_model_and_tokenizer(checkpoint_path, gpt_config_path, tokenizer, device):
    """Instantiate a GPTLanguageModel from a saved config + checkpoint."""
    gpt_config = load_config(gpt_config_path)
    vocab_size = gpt_config.pop("vocab_size")
    if vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"gpt_config.json vocab_size ({vocab_size}) doesn't match the loaded "
            f"tokenizer's vocab_size ({tokenizer.vocab_size}) -- did the vocab change "
            "since this model was trained?"
        )
    model = build_model_from_config(gpt_config, vocab_size, device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def resolve_checkpoint_path(checkpoints_dir, checkpoint_arg: str) -> Path:
    checkpoints_dir = Path(checkpoints_dir)
    if checkpoint_arg.endswith(".pt"):
        p = Path(checkpoint_arg)
        return p if p.is_absolute() or p.exists() else checkpoints_dir / checkpoint_arg
    return checkpoints_dir / f"gpt_checkpoint_{checkpoint_arg}.pt"


def generate_song(model, tokenizer, device, artist=None, title=None, max_new_tokens=500,
                   temperature=0.8, top_k=40, seed=None, output_mode="clean",
                   allow_unk=False, stop_at_song_end=False):
    if seed is not None:
        torch.manual_seed(seed)

    prompt_ids = build_prompt_ids(tokenizer, artist=artist, title=title)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    suppress_ids = set() if allow_unk else {tokenizer.unk_id}
    stop_id = tokenizer.song_end_id if stop_at_song_end else None

    with torch.no_grad():
        out = model.generate(
            idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
            suppress_ids=suppress_ids, stop_id=stop_id,
        )
    raw = tokenizer.decode(out[0].tolist(), mode="raw")

    if output_mode == "clean":
        return format_clean_song(raw, tokenizer)
    if output_mode == "tagged":
        return tokenizer.decode(out[0].tolist(), mode="tagged")
    if output_mode == "raw":
        return raw
    raise ValueError(f"Unknown output_mode {output_mode!r}, expected clean/tagged/raw")
