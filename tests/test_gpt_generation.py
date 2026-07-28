import torch

from gptlib.model.gpt import GPTLanguageModel


def _tiny_model(vocab_size=10):
    torch.manual_seed(0)
    return GPTLanguageModel(vocab_size=vocab_size, n_embd=16, context_size=8, n_head=2, n_layer=2)


def test_generate_output_shape():
    model = _tiny_model()
    idx = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=5)
    assert tuple(out.shape) == (1, 6)


def test_generate_suppress_ids_never_sampled():
    model = _tiny_model(vocab_size=10)
    idx = torch.zeros((1, 1), dtype=torch.long)
    suppress = {1, 2, 3, 4, 5, 6, 7, 8, 9}  # suppress everything except id 0
    out = model.generate(idx, max_new_tokens=20, suppress_ids=suppress)
    assert set(out[0].tolist()) <= {0}


def test_generate_stop_id_truncates_early():
    model = _tiny_model(vocab_size=3)
    idx = torch.zeros((1, 1), dtype=torch.long)
    # suppress everything except id 1, and stop as soon as id 1 is produced
    suppress = {0, 2}
    out = model.generate(idx, max_new_tokens=50, suppress_ids=suppress, stop_id=1)
    # should stop the instant the (only allowed) token 1 appears, i.e. length 2
    assert out.shape[1] == 2
    assert out[0, -1].item() == 1
