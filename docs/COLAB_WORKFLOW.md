# Colab workflow: push → clone → retrain

This is the step-by-step path from "code on my machine" to "full model
retrained on Colab Pro GPU compute." It guides through:

- My country-lyrics corpus textual from **[Kaggle link](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information)** lives somewhere a database () -- **not** in this repo, since lyrics are copyrighted and this repo is public.
- You have (or are willing to start) a Colab Pro subscription, since the
  full-scale config (`configs/default_config.json`) is sized for a GPU run
  of at least a couple hours, not a CPU session.

---

## 1. Push this repository to GitHub

From the repo root, on your own machine:

```bash
cd country-lyrics-gpt
git init
git add .
git commit -m "Initial commit: country-lyrics GPT pipeline"
```

Create an empty repository on GitHub (no README/license, so the push isn't
rejected for unrelated histories), then:

```bash
git remote add origin https://github.com/<your-username>/country-lyrics-gpt.git
git branch -M main
git push -u origin main
```

Check `.gitignore` before you push: `data/*` and `checkpoints/*` are
excluded (only `data/sample_corpus.txt` and the `.gitkeep` files are kept),
so your real corpus and trained checkpoints never end up in git history.
Checkpoints can be large -- if you want to version them anyway, use
[Git LFS](https://git-lfs.com/) rather than committing `.pt` files directly.

---

## 2. Put your corpus on Google Drive

Upload your compiled lyrics corpus (the `Artist: ... / Song: ... / ---- /
lyrics / ====` text file) to a folder in your Google Drive, e.g.:

```
My Drive/country-lyrics-gpt/raw_corpus.txt
```

Keep the same folder for everything this project writes -- preprocessed
corpus, vocab, token cache, checkpoints -- so re-running later steps doesn't
require re-uploading anything.

---

## 3. Open a new Colab notebook and select a GPU runtime

In Colab: **Runtime → Change runtime type → Hardware accelerator → GPU**
(with Colab Pro, prefer a premium/A100 GPU if you have compute units to
spare -- the full config trains meaningfully faster on one).

---

## 4. Clone the repo and mount Drive

Run each of these as separate cells:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!git clone https://github.com/<your-username>/country-lyrics-gpt.git
%cd country-lyrics-gpt
```

```python
!pip install -r requirements.txt
```

```python
!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Confirm the last line prints `True` for CUDA availability before doing any
real training -- if it doesn't, double check the runtime type from step 3.

---

## 5. Point the CLI at your Drive folder

Every subcommand takes `--data-dir` and `--checkpoints-dir`. Point both at
your mounted Drive folder so everything persists across Colab sessions
(Colab's local disk is wiped when the runtime disconnects; Drive is not):

```python
DATA_DIR = "/content/drive/MyDrive/country-lyrics-gpt/data"
CKPT_DIR = "/content/drive/MyDrive/country-lyrics-gpt/checkpoints"
RAW_CORPUS = "/content/drive/MyDrive/country-lyrics-gpt/raw_corpus.txt"
```

(Keep `RAW_CORPUS` as your own raw compiled file; the CLI will write
`corpus_preprocessed.txt`, `vocab.json`, `token_ids.pt`, etc. into
`DATA_DIR`, and everything model-related into `CKPT_DIR`.)

---

## 6. Run the pipeline

```python
!python gpt.py preprocess --input "{RAW_CORPUS}" --diagnose \
    --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

Check the `--diagnose` output for any unexpectedly large `OTHER` bucket of
unrecognized bracket tags before moving on -- it's much cheaper to fix a tag
pattern in `gptlib/data/preprocess.py` now than after a full training run.

```python
!python gpt.py tokenize --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

Read the special-token frequency warnings here. If a structural tag you
actually care about shows up as "0 occurrences" or very low, that's real
signal about your corpus, not a bug -- it means the model will never learn
that tag properly no matter how you train it.

```python
!python gpt.py baseline --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

```python
!python gpt.py train --config configs/default_config.json \
    --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

This is the long-running step. `configs/default_config.json` runs up to
50,000 steps but will stop earlier via early stopping if validation loss
stops improving (see "Overfitting" in the README) -- so "it stopped at step
14,250" is expected behavior, not a crash.

**If your Colab session disconnects mid-training:** just re-run the same
`train` command. It resumes from `checkpoints/gpt_checkpoint_latest.pt` by
default (pass `--no-resume` only if you deliberately want to start over).

```python
!python gpt.py evaluate --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}" \
    --plot-out "{CKPT_DIR}/loss_comparison.png"
```

```python
from IPython.display import Image
Image(f"{CKPT_DIR}/loss_comparison.png")
```

```python
!python gpt.py generate --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}" \
    --artist "Johnny Cash" --temperature 0.8 --max-tokens 500
```

---

## 7. Fine-tune on one artist - Cool to see performance

```python
!python gpt.py finetune --artist "Dolly Parton" --steps 300 \
    --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

```python
!python gpt.py generate --checkpoint gpt_finetuned_dolly_parton.pt \
    --artist "Dolly Parton" --data-dir "{DATA_DIR}" --checkpoints-dir "{CKPT_DIR}"
```

---

## 8. Retraining later / iterating on hyperparameters

Everything that matters lives in Drive (`DATA_DIR`, `CKPT_DIR`), not on the
Colab VM, so a fresh Colab session just needs steps 3-5 repeated, then
whichever of step 6's commands you need again. A few common cases:

- **Changed the corpus (added more songs):** re-run `preprocess` and
  `tokenize` (vocab may change size), then `train --no-resume` (a changed
  vocab_size won't match an old checkpoint).
- **Same corpus, want to try different hyperparameters:** copy
  `configs/default_config.json` to e.g. `configs/experiment_1.json`, edit
  it, and `train --config configs/experiment_1.json --checkpoints-dir
  "{CKPT_DIR}/experiment_1"` (a separate `--checkpoints-dir` keeps runs from
  overwriting each other).
- **Training stopped early and you want to push further anyway:** raise
  `--patience` and/or `--max-steps` and re-run `train` (it resumes).

---

## 9. Getting the trained model out of Colab

Since `CKPT_DIR` is already on Drive, the checkpoint (`gpt_checkpoint_best.pt`),
`gpt_config.json`, `vocab.json`, and `placeholder_tag_map.json` are already
sitting there when the session ends -- no separate export step needed.
Download that folder from Drive's web UI, or `!zip -r` it first if you'd
rather grab one file:

```python
!zip -r checkpoints_export.zip "{CKPT_DIR}"
```

then download `checkpoints_export.zip` from the Colab file browser.
