import torch

from gptlib.data.preprocess import PLACEHOLDER_TO_TAG, TAG_TO_PLACEHOLDER, build_song_record
from gptlib.data.tokenizer import CharTokenizer, UNK_CHAR


def test_round_trip_and_unk_folding():
    text = "hello world " * 20 + "\u00e9\u00e8\u00ea"  # rare accented chars appear only once each
    tok = CharTokenizer.build(text, min_char_freq=5)

    ids = tok.encode(text)
    decoded = tok.decode(ids, mode="raw")

    # the rare accented chars should have folded into UNK, everything else should round-trip
    expected = "".join(ch if ch not in "\u00e9\u00e8\u00ea" else UNK_CHAR for ch in text)
    assert decoded == expected


def test_special_tokens_get_dedicated_ids():
    record = build_song_record("Artist A", "Title A", "[Verse]\nsome lyric\n[Chorus]\nla la la")
    tok = CharTokenizer.build(record, min_char_freq=1)

    assert len(tok.special_ids) > 0
    # every reserved placeholder present in the record should map to an id in special_ids
    for ph in PLACEHOLDER_TO_TAG:
        if ph in record:
            assert tok.char_to_idx[ph] in tok.special_ids


def test_decode_modes_hide_or_reveal_special_tokens():
    record = build_song_record("Artist A", "Title A", "[Verse]\nsome lyric")
    tok = CharTokenizer.build(record, min_char_freq=1)
    ids = tok.encode(record)

    raw = tok.decode(ids, mode="raw")
    tagged = tok.decode(ids, mode="tagged")
    clean = tok.decode(ids, mode="clean")

    assert TAG_TO_PLACEHOLDER["SONG_START"] in raw
    assert "<SONG_START>" in tagged
    assert TAG_TO_PLACEHOLDER["SONG_START"] not in clean
    assert "<SONG_START>" not in clean
    assert "some lyric" in clean


def test_sanitize_user_text_strips_reserved_placeholders():
    record = build_song_record("Artist A", "Title A", "[Verse]\nsome lyric")
    tok = CharTokenizer.build(record, min_char_freq=1)

    injected = "Innocent Name" + TAG_TO_PLACEHOLDER["SONG_END"] + TAG_TO_PLACEHOLDER["SONG_START"]
    sanitized = tok.sanitize_user_text(injected)
    assert TAG_TO_PLACEHOLDER["SONG_END"] not in sanitized
    assert TAG_TO_PLACEHOLDER["SONG_START"] not in sanitized
    assert sanitized == "Innocent Name"


def test_special_token_frequency_check_warns_on_zero_occurrences(capsys):
    # Build a vocab that includes a reserved tag which never actually occurs in `ids`
    record = build_song_record("Artist A", "Title A", "[Verse]\nsome lyric")
    tok = CharTokenizer.build(record, min_char_freq=1)
    ids = torch.tensor(tok.encode("plain text with no reserved tags at all"))

    tok.check_special_token_frequencies(ids)
    captured = capsys.readouterr()
    assert "0 occurrences" in captured.out
