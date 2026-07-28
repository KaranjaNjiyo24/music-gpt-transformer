from gptlib.data.preprocess import (
    TAG_TO_PLACEHOLDER,
    classify_tag,
    preprocess_lyrics_corpus,
    preprocess_plain_corpus,
)


def test_classify_tag_variants_collapse_to_canonical():
    assert classify_tag("Verse 1") == "VERSE"
    assert classify_tag("verse 2: Dolly Parton") == "VERSE"
    assert classify_tag("Chorus") == "CHORUS"
    assert classify_tag("Pre-Chorus") == "PRECHORUS"
    assert classify_tag("Pre Chorus 2") == "PRECHORUS"
    assert classify_tag("Bridge") == "BRIDGE"
    assert classify_tag("x2") == "REPEAT"
    assert classify_tag("2x") == "REPEAT"
    assert classify_tag("Both") == "NAMED_SPEAKER"
    assert classify_tag("Dolly") == "NAMED_SPEAKER"
    assert classify_tag("???") == "UNCERTAIN"
    assert classify_tag("steel guitar") == "INSTRUMENTAL"
    assert classify_tag("something entirely unrecognized here") == "OTHER"


def test_preprocess_lyrics_corpus_wraps_boundaries_and_substitutes_tags():
    raw = (
        "Artist: Test Artist\n"
        "Song: Test Song\n"
        "----\n"
        "[Verse 1]\n"
        "a line of lyrics\n"
        "[Chorus]\n"
        "a repeated line\n"
        "====\n"
    )
    corpus, stats = preprocess_lyrics_corpus(raw)

    assert stats.n_processed == 1
    assert stats.n_skipped == 0
    assert corpus.startswith(TAG_TO_PLACEHOLDER["SONG_START"])
    assert corpus.rstrip().endswith(TAG_TO_PLACEHOLDER["SONG_END"])
    assert "Test Artist" in corpus
    assert "Test Song" in corpus
    # every bracketed tag should have been substituted -- no literal brackets survive
    assert "[Verse" not in corpus
    assert "[Chorus" not in corpus
    assert TAG_TO_PLACEHOLDER["VERSE"] in corpus
    assert TAG_TO_PLACEHOLDER["CHORUS"] in corpus


def test_preprocess_skips_malformed_blocks():
    raw = (
        "this block has no Artist:/Song: header at all\n"
        "==========\n"
        "Artist: Real Artist\n"
        "Song: Real Song\n"
        "----\n"
        "some lyrics\n"
    )
    corpus, stats = preprocess_lyrics_corpus(raw)
    assert stats.n_skipped == 1
    assert stats.n_processed == 1
    assert "Real Artist" in corpus


def test_preprocess_plain_corpus_wraps_whole_file_as_one_song():
    raw = "To be, or not to be, that is the question."
    corpus, stats = preprocess_plain_corpus(raw)
    assert stats.n_processed == 1
    assert corpus.startswith(TAG_TO_PLACEHOLDER["SONG_START"])
    assert corpus.rstrip().endswith(TAG_TO_PLACEHOLDER["SONG_END"])
    assert "To be, or not to be" in corpus
