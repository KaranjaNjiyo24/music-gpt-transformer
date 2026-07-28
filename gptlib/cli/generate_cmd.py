from .. import common
from ..data.tokenizer import CharTokenizer
from ..evaluation.generate import (
    artist_song_count,
    generate_song,
    load_model_and_tokenizer,
    resolve_checkpoint_path,
)
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--checkpoint", default="best",
                         help="'best', 'latest', or a checkpoint filename, e.g. "
                              "gpt_finetuned_dolly_parton.pt (default: best)")
    parser.add_argument("--artist", default=None,
                         help="Seed the ARTIST field, e.g. 'Kenny Rogers'. Omit it entirely "
                              "to let the model invent its own artist (and everything after).")
    parser.add_argument("--title", default=None,
                         help="Seed the TITLE field. Only takes effect if --artist is also "
                              "given -- otherwise the artist field is already unforced and "
                              "hands control to the model before --title would apply.")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-mode", choices=["clean", "tagged", "raw"], default="clean",
                         help="'clean' (default): plain lyric sheet, no reserved tokens visible. "
                              "'tagged': keep structure but show it as readable <VERSE>/<CHORUS> "
                              "markers. 'raw': literal placeholder characters, for debugging.")
    parser.add_argument("--allow-unk", action="store_true",
                         help="Allow the UNK token to be sampled (suppressed by default -- "
                              "there's rarely a good reason for output to contain it)")
    parser.add_argument("--stop-at-song-end", action="store_true",
                         help="Stop generation as soon as a SONG_END token is produced, "
                              "instead of running for the full --max-tokens")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def run(args):
    device = common.get_device(args.device)
    paths = Paths.from_args(args)

    tokenizer = CharTokenizer.load(paths.vocab_json, tag_map_path=paths.tag_map_json)
    checkpoint_path = resolve_checkpoint_path(paths.checkpoints_dir, args.checkpoint)
    model, ckpt = load_model_and_tokenizer(checkpoint_path, paths.gpt_config_json, tokenizer, device)
    common.log(f"Loaded {checkpoint_path}")

    if args.artist and paths.preprocessed_txt.exists():
        raw_text = common.read_text(paths.preprocessed_txt)
        count = artist_song_count(raw_text, tokenizer, args.artist)
        if count == 0:
            common.log(f"Warning: '{args.artist}' wasn't seen during training -- conditioning "
                       "on it is an out-of-distribution prompt and may not reflect that "
                       "artist's actual style.")
        else:
            common.log(f"'{args.artist}' appears in {count} song(s) in the training corpus")

    text = generate_song(
        model, tokenizer, device,
        artist=args.artist, title=args.title,
        max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k,
        seed=args.seed, output_mode=args.output_mode,
        allow_unk=args.allow_unk, stop_at_song_end=args.stop_at_song_end,
    )
    print()
    print(text)
