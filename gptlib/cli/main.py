import argparse
import json
import sys

from .. import __version__
from . import baseline_cmd, evaluate_cmd, finetune_cmd, generate_cmd, preprocess_cmd, showcase_cmd, tokenize_cmd, train_cmd


def build_parser():
    parser = argparse.ArgumentParser(
        prog="lyricsgpt",
        description="Preprocess, tokenize, train, evaluate, and generate from a small "
                    "char-level GPT (built from scratch: causal self-attention, cosine LR "
                    "schedule, overfitting-guarded checkpointing) trained on a lyrics corpus "
                    "with structural tags, or any plain text corpus.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparser_by_name = {}

    def add(name, module, help_text, aliases=None):
        p = subparsers.add_parser(name, help=help_text, aliases=aliases or [])
        module.add_arguments(p)
        subparser_by_name[name] = p
        for alias in aliases or []:
            subparser_by_name[alias] = p

    add("preprocess", preprocess_cmd,
        "Task 1: normalize structural tags, add song boundaries, substitute reserved placeholders")
    add("tokenize", tokenize_cmd,
        "Task 2: build the char-level vocab (incl. special tokens) and cache the encoded corpus")
    add("baseline", baseline_cmd,
        "Task 3: train the bigram baseline (a floor for the transformer's loss to beat)")
    add("train", train_cmd,
        "Task 4-6: train the GPT model, with early stopping / best-checkpoint selection")
    add("evaluate", evaluate_cmd,
        "Task 7: loss/perplexity vs. baseline, plus a structural-grammar check on generations",
        aliases=["eval"])
    add("generate", generate_cmd,
        "Task 8: sample lyrics from a trained checkpoint", aliases=["gen"])
    add("finetune", finetune_cmd,
        "Task 8: fine-tune a copy of a checkpoint on one artist's subset of the corpus")
    add("showcase", showcase_cmd,
        "Export the trained model for the browser and serve the interactive showcase in web/")

    return parser, subparser_by_name


def _apply_config_file(parser, subparser_by_name, argv):
    """If --config was passed, load the JSON file and use it to set the chosen subcommand's
    argparse defaults *before* the real parse, so explicit CLI flags still take precedence
    over the config file, which in turn takes precedence over the subcommand's hardcoded
    defaults."""
    if "--config" not in argv:
        return
    config_idx = argv.index("--config")
    config_path = argv[config_idx + 1]

    command = None
    for token in argv:
        if token in subparser_by_name:
            command = token
            break
    if command is None:
        return

    with open(config_path, encoding="utf-8") as f:
        config_values = json.load(f)

    target_parser = subparser_by_name[command]
    valid_dests = {action.dest for action in target_parser._actions}
    unknown = set(config_values) - valid_dests
    if unknown:
        print(f"Warning: ignoring unknown key(s) in {config_path}: {sorted(unknown)}", file=sys.stderr)

    target_parser.set_defaults(**{k: v for k, v in config_values.items() if k in valid_dests})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser, subparser_by_name = build_parser()
    _apply_config_file(parser, subparser_by_name, argv)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
