import json

from .. import common
from ..data.dataset import load_token_tensor
from ..data.tokenizer import CharTokenizer
from ..evaluation.evaluate import compare_to_baseline, evaluate_structure, structural_tag_usage
from ..evaluation.generate import load_model_and_tokenizer, resolve_checkpoint_path
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--checkpoint", default="best",
                         help="'best', 'latest', or a checkpoint filename (default: best)")
    parser.add_argument("--skip-baseline-compare", action="store_true",
                         help="Skip the bigram-baseline comparison (requires the `baseline` "
                              "subcommand to have been run first)")
    parser.add_argument("--skip-structure-check", action="store_true",
                         help="Skip the generated-song structural-grammar validation")
    parser.add_argument("--structure-tokens", type=int, default=3000,
                         help="How many tokens to sample when checking song structure "
                              "(default: 3000)")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--plot-out", type=str, default=None,
                         help="If set, save a validation-loss comparison plot (PNG) here "
                              "instead of trying to display it")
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
    common.log(f"Loaded {checkpoint_path} (step {ckpt.get('step', '?')}, "
               f"best_val_loss {ckpt.get('best_val_loss', float('nan')):.4f})")

    if not args.skip_baseline_compare:
        if paths.bigram_losses_json.exists() and paths.gpt_losses_json.exists():
            with open(paths.bigram_losses_json, encoding="utf-8") as f:
                bigram_history = json.load(f)
            with open(paths.gpt_losses_json, encoding="utf-8") as f:
                gpt_history = json.load(f)
            comparison = compare_to_baseline(bigram_history, gpt_history)
            common.log(f"\n{'model':<14}{'train loss':>12}{'val loss':>12}{'train ppl':>12}{'val ppl':>12}")
            for name, m in comparison.items():
                common.log(f"{name:<14}{m['train_loss']:>12.4f}{m['val_loss']:>12.4f}"
                           f"{m['train_ppl']:>12.2f}{m['val_ppl']:>12.2f}")

            if args.plot_out:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                plt.figure(figsize=(8, 5))
                plt.plot(bigram_history["step"], bigram_history["val_loss"], label="bigram (val)")
                plt.plot(gpt_history["step"], gpt_history["val_loss"], label="transformer (val)")
                plt.xlabel("step")
                plt.ylabel("validation loss")
                plt.title("Bigram vs. Transformer -- validation loss")
                plt.legend()
                plt.tight_layout()
                plt.savefig(args.plot_out)
                common.log(f"Saved plot -> {args.plot_out}")
        else:
            common.log("\nSkipping baseline comparison: run the `baseline` and `train` "
                       "subcommands first to produce both loss histories.")

    if not args.skip_structure_check:
        common.log("\nGenerated-song structural grammar check:")
        result = evaluate_structure(
            model, tokenizer, device, n_tokens=args.structure_tokens,
            temperature=args.temperature, top_k=args.top_k, seed=args.seed,
        )
        for i, song in enumerate(result["songs"]):
            status = "PASS" if song["ok"] else f"FAIL ({song['reason']})"
            common.log(f"  Song {i + 1}: {status}")
            common.log(f"           tags: {song['tags']}")
        if result["songs"]:
            common.log(f"\n{result['n_pass']}/{result['n_complete_songs_scored']} complete "
                       f"generated songs well-formed ({100 * result['pass_rate']:.0f}%)")
        common.log("(Final segment excluded from scoring -- likely truncated by "
                   "--structure-tokens, not a real failure.)")

        data = load_token_tensor(paths.token_ids_pt)
        usage = structural_tag_usage(data, tokenizer, result["tag_sequence"])
        common.log("\nStructural tag usage, real corpus vs. generated (%):")
        common.log(f"  {'tag':<14}{'real':>8}{'generated':>12}")
        for tag, real_pct, gen_pct in zip(usage["tags"], usage["real_pct"], usage["gen_pct"]):
            common.log(f"  {tag:<14}{real_pct:>8.1f}{gen_pct:>12.1f}")
