"""The browser engine (web/engine.js) is a second implementation of the model, so check
it against the PyTorch one: same logits, same tokenization, same tag classification."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from gptlib.data.preprocess import classify_tag, substitute_structural_tags
from gptlib.data.tokenizer import CharTokenizer
from gptlib.evaluation.generate import build_prompt_ids
from gptlib.model.gpt import GPTLanguageModel
from gptlib.web_export import export_web_model, quantize_rows

TEXTS = ["[Verse 2: Dolly Parton]\nab ba\n[Chorus]\nabba", "zz [x2] ab"]
TAGS = ["Verse 2: Dolly Parton", "Pre-Chorus", "x2", "repeat", "?", "Both", "Ryan Adams",
        "for love", "Guitar Solo", "Post Chorus", "break", "h"]


def test_quantize_rows_error_is_within_half_a_step():
    w = np.random.default_rng(0).normal(size=(5, 40)).astype(np.float32)
    w[2] = 0
    scale, q = quantize_rows(w)
    assert (np.abs(q * scale[:, None] - w) <= scale[:, None] / 2 + 1e-6).all()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the browser engine")
def test_browser_engine_matches_pytorch(tmp_path):
    tok = CharTokenizer()
    chars = sorted(set("ab \nAB") | set(tok.placeholder_to_tag) | {tok.unk_char})
    tok = CharTokenizer.build("".join(chars), min_char_freq=1)
    torch.manual_seed(0)
    model = GPTLanguageModel(tok.vocab_size, n_embd=16, context_size=8, n_head=2, n_layer=2).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8)  # freshly initialised weights are so small that any bug would hide
    export_web_model(model, tok, tmp_path)

    # compare against the weights the browser actually sees, i.e. after int8 rounding
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                scale, q = quantize_rows(p.numpy())
                p.copy_(torch.from_numpy(q * scale[:, None]))

    ids = [1, 4, 2, 7, 3, 9, 5, 0]
    probe = subprocess.run(
        ["node", str(Path(__file__).with_name("web_engine_probe.mjs"))],
        input=json.dumps({"dir": tmp_path.as_posix(), "ids": ids, "texts": TEXTS, "tags": TAGS}),
        capture_output=True, text=True, encoding="utf-8")
    assert probe.returncode == 0, probe.stderr
    got = json.loads(probe.stdout)

    with torch.no_grad():
        expected = model(torch.tensor([ids]))[0][0]
    assert got["simd"]
    assert torch.allclose(torch.tensor(got["logits"]), expected, atol=1e-3)
    assert torch.allclose(torch.tensor(got["plainLogits"]), expected, atol=1e-3)
    assert len(got["generated"]) == 24  # three windows long: exercises re-anchoring
    assert tok.unk_id not in got["generated"]
    assert np.allclose(got["attentionSums"], 1, atol=0.05)
    assert got["encoded"] == [tok.encode(substitute_structural_tags(t)) for t in TEXTS]
    assert got["prompts"] == [build_prompt_ids(tok, None, "x"), build_prompt_ids(tok, "Ab"),
                              build_prompt_ids(tok, "Ab", "ba")]
    assert got["classes"] == [classify_tag(t) for t in TAGS]
