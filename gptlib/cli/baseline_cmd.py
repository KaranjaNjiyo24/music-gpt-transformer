import torch

from .. import common
from ..data.dataset import Dataset, load_token_tensor
from ..data.tokenizer import CharTokenizer
from ..model.baseline import BigramLanguageModel
from ..training.train import train_bigram_baseline
from .paths import Paths


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-size", type=int, default=256)
    parser.add_argument("--report", type=int, default=250, help="Report loss every N steps")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def run(args):
    """Train the bigram baseline -- a fast, trivial model used purely as a floor for the
    real transformer's loss/perplexity to beat in `evaluate`."""
    common.set_seed(args.seed)
    device = common.get_device(args.device)
    common.log(f"Using device: {device}")

    paths = Paths.from_args(args)
    tokenizer = CharTokenizer.load(paths.vocab_json, tag_map_path=paths.tag_map_json)
    data = load_token_tensor(paths.token_ids_pt)
    dataset = Dataset.from_token_tensor(data, tokenizer.song_start_id, device, val_frac=args.val_frac)

    model = BigramLanguageModel(tokenizer.vocab_size).to(device)

    start_idx = torch.tensor([[tokenizer.song_start_id]], dtype=torch.long, device=device)
    common.log("Before training:")
    common.log(tokenizer.decode(model.generate(start_idx, max_new_tokens=200)[0].tolist(), mode="tagged"))

    history = train_bigram_baseline(
        model, dataset, args.max_steps, args.batch_size, args.context_size,
        args.report, args.lr, paths.bigram_losses_json,
    )

    common.log("After training:")
    common.log(tokenizer.decode(model.generate(start_idx, max_new_tokens=200)[0].tolist(), mode="tagged"))

    torch.save(model.state_dict(), paths.bigram_checkpoint)
    common.log(f"Saved bigram checkpoint -> {paths.bigram_checkpoint}")
    common.log(f"Saved loss history -> {paths.bigram_losses_json}")
    common.log(f"Final: train {history['train_loss'][-1]:.4f}  val {history['val_loss'][-1]:.4f}")
