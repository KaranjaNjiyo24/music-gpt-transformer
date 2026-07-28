from gptlib.data.preprocess import build_song_record
from gptlib.data.tokenizer import CharTokenizer
from gptlib.evaluation.generate import build_prompt_ids


def _tokenizer():
    record = build_song_record("Kenny Rogers", "The Gambler", "[Verse]\nsome lyric")
    return CharTokenizer.build(record, min_char_freq=1)


def test_both_fields_given_forces_full_preamble():
    tok = _tokenizer()
    tag = tok.tag_to_placeholder
    ids = build_prompt_ids(tok, artist="Kenny Rogers", title="The Gambler")
    text = tok.decode(ids, mode="raw")
    assert text == (
        tag["SONG_START"] + tag["ARTIST_START"] + "Kenny Rogers" + tag["ARTIST_END"]
        + tag["TITLE_START"] + "The Gambler" + tag["TITLE_END"] + tag["LYRICS_START"]
    )


def test_no_artist_stops_right_after_artist_start():
    tok = _tokenizer()
    tag = tok.tag_to_placeholder
    ids = build_prompt_ids(tok, artist=None, title="Ignored Because No Artist")
    text = tok.decode(ids, mode="raw")
    # nothing forced past ARTIST_START -- not even the title, even though one was passed
    assert text == tag["SONG_START"] + tag["ARTIST_START"]
    assert tag["ARTIST_END"] not in text
    assert tag["TITLE_START"] not in text


def test_artist_given_no_title_stops_right_after_title_start():
    tok = _tokenizer()
    tag = tok.tag_to_placeholder
    ids = build_prompt_ids(tok, artist="Kenny Rogers", title=None)
    text = tok.decode(ids, mode="raw")
    assert text == (
        tag["SONG_START"] + tag["ARTIST_START"] + "Kenny Rogers" + tag["ARTIST_END"] + tag["TITLE_START"]
    )
    assert tag["LYRICS_START"] not in text
