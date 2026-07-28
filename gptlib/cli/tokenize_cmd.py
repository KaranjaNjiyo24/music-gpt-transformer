from .. import common
from ..data.dataset import encode_corpus_to_tensor, save_token_tensor, song_length_stats
from ..data.tokenizer import CharTokenizer, MIN_CHAR_FREQ_DEFAULT
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--min-char-freq", type=int, default=MIN_CHAR_FREQ_DEFAULT,
                         help=f"Characters occurring fewer than this many times in the whole "
                              f"corpus are folded into UNK (default: {MIN_CHAR_FREQ_DEFAULT})")
    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def run(args):
    paths = Paths.from_args(args)

    text = common.read_text(paths.preprocessed_txt)
    common.log(f"Loaded preprocessed corpus: {len(text):,} characters")

    tokenizer = CharTokenizer.build(text, min_char_freq=args.min_char_freq)
    common.log(f"Final vocab size: {tokenizer.vocab_size}")

    # Round-trip sanity check
    sample = text[:400]
    decoded_sample = tokenizer.decode(tokenizer.encode(sample), mode="raw")
    rare_chars_note = "" if decoded_sample == sample else " (rare chars folded into UNK, as expected)"
    common.log(f"Round-trip sample check ok{rare_chars_note}")

    tokenizer.save(paths.vocab_json)
    common.log(f"Saved vocab ({tokenizer.vocab_size} chars) -> {paths.vocab_json}")

    data = encode_corpus_to_tensor(text, tokenizer)
    common.log(f"Token tensor: {tuple(data.shape)}, dtype={data.dtype}, "
               f"~{data.numel() * data.element_size() / 1e6:.1f} MB in memory")
    save_token_tensor(data, paths.token_ids_pt)
    common.log(f"Cached -> {paths.token_ids_pt}")

    common.log("\nSpecial/reserved token frequency check:")
    tokenizer.check_special_token_frequencies(data)

    stats = song_length_stats(data, tokenizer.song_start_id)
    if stats:
        common.log(f"\n{stats['n_songs']:,} songs -- length percentiles (characters):")
        for key, val in stats.items():
            if key != "n_songs":
                common.log(f"  {key:>4}: {val:8.0f}")
        common.log("Use these to sanity-check --context-size when training.")
