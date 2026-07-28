from .. import common
from ..data.dataset import Dataset, load_token_tensor
from ..data.tokenizer import CharTokenizer
from ..model.gpt import GPTLanguageModel, count_parameters, save_config
from ..training.train import train_gpt
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below "
                              "(see configs/default_config.json, configs/quickstart_config.json)")

    model_group = parser.add_argument_group("model architecture")
    model_group.add_argument("--n-embd", type=int, default=384)
    model_group.add_argument("--n-head", type=int, default=6)
    model_group.add_argument("--n-layer", type=int, default=6)
    model_group.add_argument("--context-size", type=int, default=256)
    model_group.add_argument("--dropout", type=float, default=0.2,
                              help="Higher dropout is one of the simplest overfitting "
                                   "countermeasures for a small corpus/model (default: 0.2)")

    train_group = parser.add_argument_group("training")
    train_group.add_argument("--max-steps", type=int, default=50000)
    train_group.add_argument("--batch-size", type=int, default=128)
    train_group.add_argument("--base-lr", type=float, default=3e-4)
    train_group.add_argument("--warmup-steps", type=int, default=200)
    train_group.add_argument("--grad-clip", type=float, default=1.0)
    train_group.add_argument("--weight-decay", type=float, default=0.1,
                              help="AdamW weight decay -- L2-style regularization against "
                                   "overfitting (default: 0.1)")
    train_group.add_argument("--boundary-aligned-frac", type=float, default=0.15,
                              help="Fraction of training batches sampled to start exactly on "
                                   "a SONG_START token, so the model regularly sees the "
                                   "ARTIST/TITLE/LYRICS preamble (default: 0.15)")
    train_group.add_argument("--eval-every", type=int, default=250)
    train_group.add_argument("--eval-iters", type=int, default=200)
    train_group.add_argument("--checkpoint-every", type=int, default=500)
    train_group.add_argument("--no-resume", action="store_true",
                              help="Ignore any existing latest checkpoint and start from scratch")
    train_group.add_argument("--val-frac", type=float, default=0.1)
    train_group.add_argument("--seed", type=int, default=1337)
    train_group.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    overfit_group = parser.add_argument_group("overfitting guard (best-model selection)")
    overfit_group.add_argument("--patience", type=int, default=8,
                                help="Stop early after this many evaluations with no "
                                     "improvement in smoothed validation loss (default: 8)")
    overfit_group.add_argument("--min-delta", type=float, default=0.001,
                                help="Minimum improvement in smoothed val loss to count as "
                                     "progress, for both 'best' checkpointing and early "
                                     "stopping (default: 0.001)")
    overfit_group.add_argument("--ema-beta", type=float, default=0.9,
                                help="Smoothing factor for the validation-loss EMA used to "
                                     "pick the best checkpoint (default: 0.9)")
    overfit_group.add_argument("--overfit-ratio-warn", type=float, default=1.15,
                                help="Print a warning when val_loss / train_loss exceeds this "
                                     "ratio (default: 1.15)")

    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def run(args):
    common.set_seed(args.seed)
    device = common.get_device(args.device)
    common.log(f"Using device: {device}")

    paths = Paths.from_args(args)

    tokenizer = CharTokenizer.load(paths.vocab_json, tag_map_path=paths.tag_map_json)
    data = load_token_tensor(paths.token_ids_pt)
    dataset = Dataset.from_token_tensor(data, tokenizer.song_start_id, device, val_frac=args.val_frac)
    common.log(f"Train: {len(dataset.train_data):,} tokens | Val: {len(dataset.val_data):,} tokens")

    config = dict(
        n_embd=args.n_embd, n_head=args.n_head, n_layer=args.n_layer,
        context_size=args.context_size, dropout=args.dropout,
    )

    if paths.gpt_config_json.exists() and not args.no_resume:
        common.log(f"Found existing {paths.gpt_config_json}, reusing its architecture "
                   "(delete it or pass --no-resume to start a differently-shaped model).")
    else:
        save_config(config, tokenizer.vocab_size, paths.gpt_config_json)
        common.log(f"Saved model config -> {paths.gpt_config_json}")

    model = GPTLanguageModel(vocab_size=tokenizer.vocab_size, **config).to(device)
    n_params = count_parameters(model)
    common.log(f"Model has {n_params:,} trainable parameters ({n_params / 1e6:.2f}M)")

    history = train_gpt(
        model, dataset, config,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        context_size=args.context_size,
        checkpoint_best_path=paths.gpt_checkpoint_best,
        checkpoint_latest_path=paths.gpt_checkpoint_latest,
        losses_path=paths.gpt_losses_json,
        base_lr=args.base_lr,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        weight_decay=args.weight_decay,
        boundary_aligned_frac=args.boundary_aligned_frac,
        eval_every=args.eval_every,
        eval_iters=args.eval_iters,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
        patience=args.patience,
        min_delta=args.min_delta,
        ema_beta=args.ema_beta,
        overfit_ratio_warn=args.overfit_ratio_warn,
    )

    final_step = history["step"][-1] if history["step"] else 0
    common.log(f"Training finished at step {final_step}.")
    common.log(f"Best checkpoint -> {paths.gpt_checkpoint_best}")
    common.log(f"Latest checkpoint -> {paths.gpt_checkpoint_latest}")
