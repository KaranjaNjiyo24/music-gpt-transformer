import functools
import http.server
from pathlib import Path

from .. import common
from ..data.tokenizer import CharTokenizer
from ..evaluation.generate import load_model_and_tokenizer, resolve_checkpoint_path
from ..web_export import export_web_model
from .paths import Paths

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def add_arguments(parser):
    parser.add_argument("--config", type=str, default=None,
                         help="JSON file of default values for any flag below")
    parser.add_argument("--checkpoint", default="best",
                         help="'best', 'latest', or a checkpoint filename (default: best)")
    parser.add_argument("--export", action="store_true",
                         help="Re-export the checkpoint into web/model/ even if files exist there")
    parser.add_argument("--no-serve", action="store_true",
                         help="Export if needed, then exit without starting the local server")
    parser.add_argument("--port", type=int, default=8000)
    Paths.add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def export(args, out_dir):
    paths = Paths.from_args(args)
    tokenizer = CharTokenizer.load(paths.vocab_json, tag_map_path=paths.tag_map_json)
    checkpoint_path = resolve_checkpoint_path(paths.checkpoints_dir, args.checkpoint)
    model, ckpt = load_model_and_tokenizer(
        checkpoint_path, paths.gpt_config_json, tokenizer, common.get_device("cpu"))
    info = {"step": ckpt.get("step"), "best_val_loss": ckpt.get("best_val_loss")}
    meta = export_web_model(model, tokenizer, out_dir, info)
    common.log(f"Exported {checkpoint_path} -> {out_dir} ({meta['bytes'] / 1e6:.1f} MB)")


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows can map .js to text/plain in the registry, which browsers refuse for modules
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".json": "application/json"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def run(args):
    out_dir = WEB_DIR / "model"
    if args.export or not (out_dir / "weights.bin").exists():
        export(args, out_dir)
    if args.no_serve:
        return
    handler = functools.partial(Handler, directory=str(WEB_DIR))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        common.log(f"Showcase running at http://localhost:{args.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
