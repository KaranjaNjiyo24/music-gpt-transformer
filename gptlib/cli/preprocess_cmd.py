from collections import Counter

from .. import common
from ..data.preprocess import BRACKET_TAG_RE, classify_tag, run_preprocess
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--input", type=str, required=True,
                         help="Raw compiled corpus (Artist:/Song:/----/lyrics/==== blocks), "
                              "or any plain text file when --mode plain")
    parser.add_argument("--mode", choices=["lyrics", "plain"], default="lyrics",
                         help="'lyrics' parses Artist:/Song: headers and structural tags; "
                              "'plain' wraps a headerless corpus (e.g. tinyshakespeare.txt) "
                              "as a single boundary-tagged document (default: lyrics)")
    parser.add_argument("--diagnose", action="store_true",
                         help="Print the top unique bracket-tag variants and how they'd be "
                              "classified, before writing any output (useful the first time "
                              "you run this on a new scrape)")
    Paths.add_arguments(parser)  # adds --data-dir / --checkpoints-dir
    parser.set_defaults(func=run)
    return parser


def run(args):
    paths = Paths.from_args(args)

    if args.diagnose:
        raw_text = common.read_text(args.input)
        raw_tags = BRACKET_TAG_RE.findall(raw_text)
        tag_counts = Counter(t.strip().lower() for t in raw_tags)
        common.log(f"Found {len(raw_tags):,} bracketed tags, {len(tag_counts):,} unique variants\n")
        common.log("Top 30 tag variants -> canonical category:")
        for tag, count in tag_counts.most_common(30):
            common.log(f"  [{tag}] x{count:<6} -> {classify_tag(tag)}")
        common.log()

    stats = run_preprocess(args.input, paths.preprocessed_txt, paths.tag_map_json, mode=args.mode)

    common.log(f"Parsed {stats.n_song_blocks:,} song block(s)")
    common.log(f"Processed {stats.n_processed:,}, skipped {stats.n_skipped} malformed block(s)")
    common.log(f"Final corpus length: {stats.corpus_chars:,} characters")
    common.log(f"Saved preprocessed corpus -> {paths.preprocessed_txt}")
    common.log(f"Saved placeholder tag map -> {paths.tag_map_json}")

    leftover = stats.raw_tag_counts.get("__leftover_after_substitution__", 0)
    if leftover:
        common.log(f"Warning: {leftover} bracket tag(s) survived substitution -- some song "
                    "block(s) likely slipped past the header regex. Check --diagnose output.")
