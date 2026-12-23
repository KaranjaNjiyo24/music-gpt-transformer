# Music-GPT-Transformer 🎸

## Introduction

This is my Build Fellowship capstone project - and yes, it is also 100%
a passion project, because I am an unapologetic, three-chords-and-the-truth,
*avid* country music fan. Woohoo! 🤠

Somewhere between "Coward of the County" and the fourth time I explained to
a non-country-fan why "The Gambler" is actually a life philosophy, I decided
the only reasonable next step was to train a language model to write country
songs from scratch. So: this repo builds a small GPT-style transformer,
character by character, and teaches it verses, choruses, bridges, and the
general emotional physics of a country song, in tribute to the King of
Gamblers himself, Kenny Rogers.

It also happens to be a genuinely complete, tested, from-scratch transformer
implementation (causal self-attention, cosine LR schedule with warmup,
overfitting-guarded training, the works) — the sass is a bonus feature, not
a substitute for the engineering. Both things are true at once, much like
"you gotta know when to hold 'em."

The rest of this README is the practical part: how the pieces fit together,
and - the part you're here for — how to actually load the trained model and
make it write you a song.

---

## How the repo is organized

| Concern | Where it lives | Why |
|---|---|---|
| Tag normalization, song-boundary wrapping, placeholder substitution | `gptlib/data/preprocess.py` | Keeps the "what is a `[Verse 2: Dolly Parton]` really?" mess out of everything downstream |
| Special-token bookkeeping | `gptlib/data/tokenizer.py` | One place that knows which ids are reserved, so training/generation reason about them explicitly |
| Model | `gptlib/model/` | Zero knowledge of lyrics, artists, or tags -- just tensors and a `vocab_size` |
| Training + overfitting guard | `gptlib/training/train.py` | EMA-smoothed validation loss, patience-based early stopping, best-checkpoint selection |
| Evaluation | `gptlib/evaluation/evaluate.py` | Loss/perplexity vs. a bigram baseline, plus an automated song-grammar validator |
| Generation | `gptlib/evaluation/generate.py` | Sampling + the clean/tagged/raw output modes |
| Browser showcase | `web/`, `gptlib/web_export.py` | The trained model running client-side, with its internals visible |
| CLI | `gptlib/cli/` | Thin argparse wrappers; `gpt.py` at the repo root is the one-line entrypoint |

Full training instructions (Colab Pro, GPU, the whole pipeline from raw
corpus to checkpoint) are in **[docs/COLAB_WORKFLOW.md](docs/COLAB_WORKFLOW.md)**.
Everything below assumes you already have (or are about to download) a
**trained checkpoint**, and just want to generate songs with it.

---

## Getting the trained model

The trained checkpoint is downloadable here:

> **[Trained model files → Google Drive folder](https://drive.google.com/drive/folders/1k3EdRWGR_odl1sZTEoJhBRB5fOI9Qe5x?usp=drive_link)**

A "model" here is actually **four files**, since the checkpoint alone
doesn't know how to turn text into numbers or back:

| File | What it is |
|---|---|
| `checkpoints/gpt_checkpoint_best.pt` | The trained weights |
| `checkpoints/gpt_config.json` | The architecture those weights assume (layers, heads, etc.) |
| `data/vocab.json` | The character vocabulary the weights were trained on |
| `data/placeholder_tag_map.json` | The reserved-tag lookup (`SONG_START`, `VERSE`, ...) |

The Drive folder holds these as loose files, with the weights named
`gpt_music_model.pt`. From the repo root, download them and move each one to
where the CLI looks for it:

```bash
pip install gdown
gdown "https://drive.google.com/drive/folders/1k3EdRWGR_odl1sZTEoJhBRB5fOI9Qe5x?usp=drive_link" -O model-download
mv model-download/gpt_music_model.pt checkpoints/gpt_checkpoint_best.pt
mv model-download/gpt_config.json checkpoints/
mv model-download/vocab.json model-download/placeholder_tag_map.json data/
```

---

## The interactive showcase

```bash
python gpt.py showcase --export
```

This converts the checkpoint for the browser and serves `web/` at
http://localhost:8000. The page runs the real model client-side, with no
Python behind it, and walks through:

1. **Write a song** - generate live, then click any character to see its
   attention (by block and head), the odds it was picked at, and the model's
   best guess after each block.
2. **Tokens** - edit raw lyrics and watch tag normalization and encoding.
3. **Architecture** - the block diagram and where the 10.8M parameters sit.
4. **Results** - loss against the bigram baseline, and how often sampled songs
   are well-formed (`python scripts/structure_check.py` reproduces that count).

`web/engine.js` is a second implementation of the model; `tests/test_web_export.py`
holds it to the PyTorch one (that test needs Node). After `--export`, `web/` is a
self-contained static site and can be hosted anywhere.

---

## Generating a song

The quickest path is the CLI:

```bash
./gpt.py generate --artist "Kenny Rogers" --temperature 0.8 --max-tokens 500
```

Or, the same thing as plain Python (handy in a notebook, or if you want to
do something with the output besides print it):

```python
import torch
from gptlib.data.tokenizer import CharTokenizer
from gptlib.evaluation.generate import generate_song, load_model_and_tokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = CharTokenizer.load(
    "data/vocab.json", tag_map_path="data/placeholder_tag_map.json"
)
model, ckpt = load_model_and_tokenizer(
    "checkpoints/gpt_checkpoint_best.pt", "checkpoints/gpt_config.json", tokenizer, device
)

song = generate_song(
    model, tokenizer, device,
    artist="Kenny Rogers",
    title=None,
    max_new_tokens=500,
    temperature=0.8,
    top_k=40,
    seed=42,
    output_mode="clean",
)
print(song)
```

`output_mode="clean"` (the default) means you get back a plain lyric sheet
— artist, title, then lyrics — with none of the reserved training tokens
(`SONG_START`, `VERSE`, etc.) visible. Use `output_mode="tagged"` if you
want to see the song's structure instead (more on that below).

### What happens when you leave the artist out

Drop `artist` entirely (or pass `artist=None` / omit `--artist` on the CLI)
and the model doesn't just leave the field blank — **it writes its own
artist name**, then its own title, then the lyrics, exactly the way it
learned to from every training example. You're handing it a blank page
instead of a fill-in-the-blank.

```python
song = generate_song(
    model, tokenizer, device,
    artist=None,     
    title=None,
    max_new_tokens=500,
    temperature=0.8,
    top_k=40,
    seed=42,
    output_mode="clean",
)
print(song)
```

Here's real output from `--output-mode tagged` on this repo's tiny
quickstart demo model (a couple hundred training steps on a handful of toy
songs, so treat the *words* as gibberish — what matters is the mechanism):

```
<SONG_START><ARTIST_START>Na Onid
<ARTIST_START>LeSlw bT<ARTIST_END><TITLE_START><LYRICS_START>R,ry uwmcy...
```

See it? `<ARTIST_START>` is followed by the model's own invented text
(`Na Onid`) before it decides to close the field with `<ARTIST_END>` on its
own — nobody told it what to write there. A model trained on the real,
full-size corpus does this the same way, just with actual words instead of
noise.

One ordering quirk worth knowing: fields are seeded **in order** — artist,
then title. The *first* one you leave out hands control to the model for
everything after it, including any later field. So `--title "The Gambler"`
with no `--artist` won't force the title either — the artist field was
already left open, so the model's writing everything from there on,
title included. If you want a specific title, give it a specific artist too.

### What `temperature` and `max_tokens` actually do

**`temperature`** controls how much of a risk-taker the model is at each
character:

- **Low** (`~0.4`–`0.6`): plays it safe. Sticks close to the most likely
  next character every time, which means more repetition and more
  grammatical, "sounds like the training data" text — but also more boring,
  and more likely to loop.
- **Medium** (`~0.7`–`0.9`, the sweet spot for lyrics): a reasonable mix of
  coherent and interesting. This is the default (`0.8`) for a reason.
- **High** (`~1.0`+): a bigger risk-taker. More creative and surprising word
  choices, but also more likely to wander into nonsense the higher you go.

**`max_tokens`** (`max_new_tokens` in the Python API) is simply *how many
characters to generate* after the prompt — i.e., how long the output is.
Since this is a character-level model, ~500 tokens is roughly a verse and a
chorus's worth of text, not 500 words. If you'd rather stop exactly when
the model signals the song is actually finished (instead of cutting off
mid-line at your token limit), add `--stop-at-song-end` on the CLI or
`stop_id=tokenizer.song_end_id` in Python.

---

## Overfitting: how training decides what "best" means

Validation loss from a single batch is noisy, so training doesn't
checkpoint on the raw number:

- Val loss is smoothed with an EMA (`--ema-beta`, default `0.9`).
- The "best" checkpoint is only overwritten when the smoothed value improves
  by more than `--min-delta` (default `0.001`) — prevents best-checkpoint
  churn on noise.
- If smoothed val loss hasn't improved for `--patience` evaluations
  (default `8`), training stops early even if `--max-steps` hasn't been hit.
- Every evaluation checks `val_loss / train_loss` against
  `--overfit-ratio-warn` (default `1.15`) and warns if train and validation
  loss have diverged — the classic overfitting signature.

## Running tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```


## Repository layout

```
gpt.py                        <- CLI entrypoint (executable)
configs/
  default_config.json         <- full-scale run (Colab Pro GPU)
  quickstart_config.json       <- tiny/fast, CPU sanity check
gptlib/
  data/        preprocess.py, tokenizer.py, dataset.py
  model/       attention.py, layers.py, gpt.py, baseline.py
  training/    train.py, finetune.py
  evaluation/  evaluate.py, generate.py
  cli/         one subcommand per file
data/                              <- gitignored corpus/vocab/tensors (+ tiny sample_corpus.txt)
checkpoints/                       <- gitignored model config/checkpoints/loss histories
notebooks/country_lyrics_llm.ipynb <- original exploratory notebook, kept for provenance
tests/
docs/COLAB_WORKFLOW.md             <- git push -> Colab clone -> retrain, step by step
```

*"You gotta know when to hold 'em" - and apparently, also when to stop
early on validation loss.*
