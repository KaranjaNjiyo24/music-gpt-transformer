# country-lyrics-gpt

A small, from-scratch, character-level GPT (causal self-attention, cosine LR
schedule with warmup, KV-free autoregressive decoding) for generating
country-song lyrics -- refactored out of an exploratory Colab notebook into a
proper package + CLI.

It is **dataset-agnostic by construction**: `gptlib/model/` only ever sees
tensors of token ids. `gptlib/data/` is what knows about song structure
(`[Verse]`, `[Chorus]`, ...) and document boundaries. That split is what lets
the exact same CLI train on a country-lyrics corpus *or* on a plain corpus
like `tinyshakespeare.txt` (see `--mode plain` below).

## Why this repo is organized this way

| Concern | Where it lives | Why |
|---|---|---|
| Tag normalization, song-boundary wrapping, placeholder substitution | `gptlib/data/preprocess.py` | Keeps the "what is a `[Verse 2: Dolly Parton]` really?" mess out of everything downstream |
| Special-token bookkeeping | `gptlib/data/tokenizer.py` | One place that knows which ids are reserved, so training/generation can reason about them explicitly instead of re-deriving a Unicode range in three different modules |
| Model | `gptlib/model/` | Zero knowledge of lyrics, artists, or tags -- just tensors and a `vocab_size` |
| Training + overfitting guard | `gptlib/training/train.py` | EMA-smoothed validation loss, patience-based early stopping, best-checkpoint selection |
| Evaluation | `gptlib/evaluation/evaluate.py` | Loss/perplexity vs. a bigram baseline, plus an automated song-grammar validator |
| Generation | `gptlib/evaluation/generate.py` | Sampling + the clean/tagged/raw output modes (see below) |
| CLI | `gptlib/cli/` | Thin argparse wrappers around the above; `gpt.py` at the repo root is the one-line entrypoint |

## Special tokens: how this repo keeps them from leaking into the output

The placeholder scheme (`SONG_START`, `ARTIST_START`/`END`, `VERSE`,
`CHORUS`, ...) is what lets the model learn song structure -- every training
example contains them, so the model is *supposed* to reproduce them
internally. What it shouldn't do is hand them back to someone who just asked
for a song. Three concrete mechanisms enforce that boundary:

1. **`CharTokenizer.check_special_token_frequencies`** (run automatically by
   `gpt.py tokenize`) warns if any reserved tag is rare or absent in the
   training data -- an under-trained special-token embedding is the most
   common root cause of a model emitting one in an implausible spot.
2. **`GPTLanguageModel.generate(..., suppress_ids=..., stop_id=...)`** can
   mask specific token ids out of every sampling step (the CLI does this for
   the UNK token by default) and/or stop generation the instant a given id
   (e.g. `SONG_END`) is produced, via `--allow-unk` / `--stop-at-song-end`.
3. **Output modes** on `gpt.py generate --output-mode {clean,tagged,raw}`:
   - `clean` (**default**) -- plain lyric sheet, every reserved token
     stripped, artist/title parsed out into a header.
   - `tagged` -- keeps structure but renders it as readable
     `<VERSE>`/`<CHORUS>` markers, for inspecting song structure.
   - `raw` -- literal placeholder characters, for debugging the
     tokenizer/model directly.

## Quickstart (verify the pipeline works, ~1-2 minutes on CPU)

```bash
pip install -r requirements.txt

./gpt.py preprocess --input data/sample_corpus.txt --diagnose
./gpt.py tokenize --min-char-freq 1
./gpt.py baseline --max-steps 100 --batch-size 8 --context-size 32 --report 50
./gpt.py train --config configs/quickstart_config.json
./gpt.py evaluate --structure-tokens 300
./gpt.py generate --artist "Sample Artist One" --max-tokens 200
```

`data/sample_corpus.txt` is a handful of short, invented (non-copyrighted)
sample lyrics, included only so the whole pipeline can be exercised without
a real corpus. Its outputs will be gibberish -- that's expected from ~5KB of
text and a few hundred training steps. This is a "does the plumbing work"
check, not a demo of quality.

## Reproducing the full model (real corpus, Colab Pro GPU)

See **[docs/COLAB_WORKFLOW.md](docs/COLAB_WORKFLOW.md)** for the full,
step-by-step guide: pushing this repo to GitHub, cloning it into Colab,
mounting your corpus from Drive, and running the full training/fine-tuning
pipeline with `configs/default_config.json`.

**Your lyrics corpus is not included in this repo and should not be
committed to a public one** -- lyrics are copyrighted. `data/` only ships
the tiny synthetic sample above; supply your own compiled corpus as
`--input` to `preprocess`.

## CLI reference

Every subcommand accepts `--config path/to/config.json` to set defaults from
a file (explicit CLI flags still win), plus `--data-dir` (default `data/`)
and `--checkpoints-dir` (default `checkpoints/`). Run `./gpt.py <command>
--help` for the full flag list.

```
./gpt.py preprocess --input RAW.txt [--mode lyrics|plain] [--diagnose]
./gpt.py tokenize [--min-char-freq N]
./gpt.py baseline [--max-steps N] [--batch-size N] [--context-size N]
./gpt.py train [--config configs/default_config.json] [--patience N] [--min-delta F] ...
./gpt.py evaluate [--checkpoint best|latest|FILE.pt] [--plot-out loss.png]
./gpt.py generate [--artist NAME] [--title NAME] [--output-mode clean|tagged|raw]
./gpt.py finetune --artist "Exact Artist Name" [--steps N]
```

## Overfitting: how `train` decides what "best" means

Validation loss from a single evaluation batch is noisy, so `train` doesn't
checkpoint on the raw number:

- Val loss is smoothed with an EMA (`--ema-beta`, default 0.9).
- The "best" checkpoint is only overwritten when the smoothed value improves
  by more than `--min-delta` (default 0.001) -- this prevents best-checkpoint
  churn on noise.
- If smoothed val loss hasn't improved for `--patience` evaluations (default
  8), training stops early even if `--max-steps` hasn't been reached.
- Every evaluation also checks `val_loss / train_loss` against
  `--overfit-ratio-warn` (default 1.15) and prints a warning if training and
  validation loss have diverged -- the standard overfitting signature.
- `--weight-decay` (default 0.1) and `--dropout` (default 0.2) are exposed
  as first-class flags, since they're usually the first two knobs worth
  turning if the warning above fires a lot.

## Running tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

Tests cover: causal-mask correctness, tokenizer round-tripping and special
token handling, tag-classification/preprocessing, dataset splitting/
batching, and generation-time token suppression/early-stop behavior. None of
them require a GPU or a real corpus.

## Repository layout

```
gpt.py                        <- CLI entrypoint (executable)
README.md
requirements.txt / pyproject.toml
configs/
  default_config.json         <- full-scale run (Colab Pro GPU)
  quickstart_config.json       <- tiny/fast, CPU sanity check
gptlib/
  common.py                   <- logging/device/seed helpers
  data/
    preprocess.py              <- Task 1: tag normalization, boundaries, placeholders
    tokenizer.py                <- Task 2: char vocab + special-token registry
    dataset.py                  <- boundary-aware split, batching
  model/
    attention.py, layers.py, gpt.py, baseline.py
  training/
    train.py                    <- training loop + overfitting guard
    finetune.py                  <- artist-conditioned fine-tuning
  evaluation/
    evaluate.py                  <- loss/perplexity + structural grammar validator
    generate.py                   <- sampling + clean/tagged/raw output
  cli/                            <- argparse subcommands, one file each
data/                              <- gitignored corpus/vocab/tensors (+ tiny sample_corpus.txt)
checkpoints/                       <- gitignored model config/checkpoints/loss histories
notebooks/country_lyrics_llm.ipynb <- original exploratory notebook, kept for provenance
tests/
docs/COLAB_WORKFLOW.md             <- git push -> Colab clone -> retrain, step by step
```
