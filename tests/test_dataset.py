import torch

from gptlib.data.dataset import Dataset, boundary_aware_split


def test_boundary_aware_split_snaps_to_song_start():
    # song_start_id = 9; songs start at positions 0, 10, 20, 30 (each 10 tokens long)
    song_start_id = 9
    data = torch.tensor(
        [9] + list(range(9)) +   # song 0: positions 0-9
        [9] + list(range(9)) +   # song 1: positions 10-19
        [9] + list(range(9)) +   # song 2: positions 20-29
        [9] + list(range(9))     # song 3: positions 30-39
    )
    train_data, val_data, split_idx = boundary_aware_split(data, song_start_id, val_frac=0.25)
    assert split_idx % 10 == 0, "split point should land exactly on a song boundary"
    assert len(train_data) + len(val_data) == len(data)


def test_get_batch_shapes():
    song_start_id = 0
    data = torch.arange(200) % 50  # arbitrary token ids, some zeros scattered in
    dataset = Dataset.from_token_tensor(data, song_start_id, torch.device("cpu"), val_frac=0.2)

    x, y = dataset.get_batch("train", batch_size=4, context_size=8)
    assert tuple(x.shape) == (4, 8)
    assert tuple(y.shape) == (4, 8)
    # y should be x shifted by one position
    assert torch.equal(y[:, :-1], x[:, 1:])
