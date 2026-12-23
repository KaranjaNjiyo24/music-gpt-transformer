"""Task 6 -- Training loop.

Beyond the basic "AdamW + cosine LR warmup/decay + grad clipping" loop, this
module is specifically responsible for **not overfitting silently**:

* Validation loss is smoothed with an EMA before it's used to decide what
  "best" means -- a single noisy eval batch shouldn't get checkpointed as
  the model to ship.
* ``best`` is only saved when the *smoothed* val loss actually improves by
  more than ``min_delta`` (a relative threshold), so the best checkpoint
  doesn't churn on noise.
* Early stopping: if smoothed val loss hasn't improved for ``patience``
  evaluations, training stops even if ``max_steps`` hasn't been reached.
* Every eval also records the train/val gap. If that gap grows past
  ``overfit_ratio_warn`` (val loss / train loss), a warning is printed --
  this is the standard "train keeps improving, val has turned around"
  overfitting signature, and it's better to see it in the log than to
  discover it after the fact from a loss curve plot.

The result is that ``--out`` always ends up with the checkpoint that
generalized best according to validation loss, not simply "whatever the
weights were after N steps".
"""
import json
import math
import time
from pathlib import Path

import torch


def get_lr(step, max_steps, base_lr, warmup_steps=200, min_lr_ratio=0.1):
    """Linear warmup for warmup_steps, then cosine decay down to min_lr_ratio * base_lr."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    min_lr = base_lr * min_lr_ratio
    return min_lr + (base_lr - min_lr) * cosine


@torch.no_grad()
def estimate_loss(model, dataset, batch_size, context_size, eval_iters=200):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = dataset.get_batch(split, batch_size, context_size)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(path, model, optimizer, step, best_val_loss, ema_val_loss, config):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "ema_val_loss": ema_val_loss,
        "config": config,
    }, path)


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


class OverfitGuard:
    """Tracks a smoothed validation loss and decides when to checkpoint 'best' /
    stop early, so overfitting doesn't silently produce a worse saved model."""

    def __init__(self, ema_beta=0.9, min_delta=0.001, patience=8, overfit_ratio_warn=1.15):
        self.ema_beta = ema_beta
        self.min_delta = min_delta
        self.patience = patience
        self.overfit_ratio_warn = overfit_ratio_warn
        self.ema_val_loss = None
        self.best_ema_val_loss = float("inf")
        self.evals_since_improvement = 0

    def update(self, train_loss: float, val_loss: float):
        """Returns (is_new_best, should_stop)."""
        self.ema_val_loss = (
            val_loss if self.ema_val_loss is None
            else self.ema_beta * self.ema_val_loss + (1 - self.ema_beta) * val_loss
        )

        is_new_best = False
        if self.ema_val_loss < self.best_ema_val_loss - self.min_delta:
            self.best_ema_val_loss = self.ema_val_loss
            self.evals_since_improvement = 0
            is_new_best = True
        else:
            self.evals_since_improvement += 1

        if train_loss > 0 and (val_loss / train_loss) > self.overfit_ratio_warn:
            print(f"  WARNING: val/train loss ratio {val_loss / train_loss:.2f} exceeds "
                  f"{self.overfit_ratio_warn} -- possible overfitting. Consider more "
                  "dropout/weight_decay, a smaller model, or stopping soon.")

        should_stop = self.evals_since_improvement >= self.patience
        return is_new_best, should_stop


def train_bigram_baseline(model, dataset, max_steps, batch_size, context_size,
                           report_frequency, lr, losses_path):
    """A short, simple training loop for the bigram baseline -- no LR schedule, no
    checkpointing, no early stopping. It exists purely to give evaluate.py a
    "worse than this would mean something is broken" floor to compare against."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = {"step": [], "train_loss": [], "val_loss": []}

    for step in range(max_steps):
        xb, yb = dataset.get_batch("train", batch_size, context_size)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % report_frequency == 0 or step == max_steps - 1:
            losses = estimate_loss(model, dataset, batch_size, context_size, eval_iters=100)
            history["step"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            print(f"Step {step:6d}/{max_steps}  train {losses['train']:.4f}  val {losses['val']:.4f}")

    Path(losses_path).parent.mkdir(parents=True, exist_ok=True)
    with open(losses_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return history


def train_gpt(
    model,
    dataset,
    config: dict,
    max_steps: int,
    batch_size: int,
    context_size: int,
    checkpoint_best_path,
    checkpoint_latest_path,
    losses_path,
    base_lr=3e-4,
    warmup_steps=200,
    grad_clip=1.0,
    weight_decay=0.1,
    boundary_aligned_frac=0.15,
    eval_every=250,
    eval_iters=200,
    checkpoint_every=500,
    resume=True,
    use_amp=None,
    patience=8,
    min_delta=0.001,
    ema_beta=0.9,
    overfit_ratio_warn=1.15,
    on_report=None,
):
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    use_amp = (device.type == "cuda") if use_amp is None else use_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    guard = OverfitGuard(ema_beta=ema_beta, min_delta=min_delta, patience=patience,
                          overfit_ratio_warn=overfit_ratio_warn)

    start_step = 0
    history = {"step": [], "train_loss": [], "val_loss": [], "ema_val_loss": [], "lr": []}

    if resume and Path(checkpoint_latest_path).exists():
        ckpt = load_checkpoint(checkpoint_latest_path, model, optimizer, device)
        start_step = ckpt["step"]
        guard.best_ema_val_loss = ckpt.get("ema_val_loss", ckpt.get("best_val_loss", float("inf")))
        guard.ema_val_loss = guard.best_ema_val_loss
        print(f"Resumed from checkpoint at step {start_step} "
              f"(best smoothed val loss so far: {guard.best_ema_val_loss:.4f})")
        if Path(losses_path).exists():
            with open(losses_path, encoding="utf-8") as f:
                history = json.load(f)

    t0 = time.time()
    stopped_early = False
    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, base_lr, warmup_steps=warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        xb, yb = dataset.get_training_batch(batch_size, context_size, boundary_aligned_frac)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        is_eval_step = step % eval_every == 0 or step == max_steps - 1
        if is_eval_step:
            losses = estimate_loss(model, dataset, batch_size, context_size, eval_iters=eval_iters)
            elapsed_min = (time.time() - t0) / 60

            is_new_best, should_stop = guard.update(losses["train"], losses["val"])

            history["step"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            history["ema_val_loss"].append(guard.ema_val_loss)
            history["lr"].append(lr)

            print(f"Step {step:6d}/{max_steps}  train {losses['train']:.4f}  "
                  f"val {losses['val']:.4f}  ema_val {guard.ema_val_loss:.4f}  "
                  f"lr {lr:.2e}  elapsed {elapsed_min:.1f}m"
                  f"{'  <- new best' if is_new_best else ''}")
            if on_report is not None:
                on_report(step, losses, guard.ema_val_loss)

            if is_new_best:
                save_checkpoint(checkpoint_best_path, model, optimizer, step,
                                 guard.best_ema_val_loss, guard.ema_val_loss, config)

            if should_stop:
                print(f"Early stopping: no improvement in smoothed val loss for "
                      f"{guard.patience} evaluations (best ema_val_loss="
                      f"{guard.best_ema_val_loss:.4f}). Stopping at step {step}.")
                stopped_early = True

        if step % checkpoint_every == 0 or step == max_steps - 1 or stopped_early:
            save_checkpoint(checkpoint_latest_path, model, optimizer, step,
                             guard.best_ema_val_loss, guard.ema_val_loss, config)
            Path(losses_path).parent.mkdir(parents=True, exist_ok=True)
            with open(losses_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        if stopped_early:
            break

    return history
