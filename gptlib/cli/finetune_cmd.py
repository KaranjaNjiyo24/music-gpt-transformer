from .. import common
from ..data.tokenizer import CharTokenizer
from ..evaluation.generate import resolve_checkpoint_path
from ..model.gpt import load_config
from ..training.finetune import build_artist_subset, finetune_on_artist
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--artist", type=str, required=True,
                         help="Exact artist string as it appears in the training corpus")
    parser.add_argument("--base-checkpoint", default="best",
                         help="'best', 'latest', or a checkpoint filename to fine-tune from "
                              "(default: best)")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def run(args):
    device = common.get_device(args.device)
    paths = Paths.from_args(args)

    tokenizer = CharTokenizer.load(paths.vocab_json, tag_map_path=paths.tag_map_json)
    raw_text = common.read_text(paths.preprocessed_txt)
    config = load_config(paths.gpt_config_json)
    config.pop("vocab_size", None)

    base_checkpoint_path = resolve_checkpoint_path(paths.checkpoints_dir, args.base_checkpoint)

    artist_subset = build_artist_subset(raw_text, tokenizer.tag_to_placeholder, args.artist, tokenizer)
    artist_slug = args.artist.lower().replace(" ", "_")

    ckpt_path, history = finetune_on_artist(
        base_checkpoint_path, config, tokenizer.vocab_size, device,
        artist_subset, artist_slug, out_dir=paths.checkpoints_dir,
        steps=args.steps, batch_size=args.batch_size, base_lr=args.base_lr,
        warmup_steps=args.warmup_steps, grad_clip=args.grad_clip,
    )
    common.log(f"\nFine-tuned checkpoint ready: {ckpt_path}")
    common.log(f"Generate from it with: --checkpoint {ckpt_path.name}")
