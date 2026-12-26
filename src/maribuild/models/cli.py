"""maribuild models list [--vocab N]
maribuild models inspect [NAME] [--vocab N] [--dimensions JSON] [--out DIR]"""

import argparse
import inspect
import re
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="maribuild models")
    commands = parser.add_subparsers(dest="command", required=True)
    ls = commands.add_parser("list", help="list every model with its parent and parameter counts")
    ls.add_argument("--vocab", type=int, default=50263, help="vocabulary size (default GPT-2 + specials)")
    ins = commands.add_parser("inspect", help="write model graphs to the docs library")
    ins.add_argument("name", nargs="?",
                     help='"gpt:GPT", "maribuild.models.gpt:GPT" or a class name; all models if omitted')
    ins.add_argument("--vocab", type=int, default=50263)
    ins.add_argument("--dimensions", default="{}", help="ModelDimensions fields as JSON")
    ins.add_argument("--out", type=Path, default=Path("docs/models"))
    args = parser.parse_args(argv)

    from maribuild.train.schema import ModelDimensions
    from .graph import graph, write
    from .registry import all_models, find

    if args.command == "list":
        dims = ModelDimensions()
        for name, cls in all_models().items():
            parent = cls.__mro__[1].__name__
            counts = cls(dims, args.vocab).parameter_counts()
            doc = re.split(r"[.:]\s+(?=[A-Z])", " ".join((inspect.getdoc(cls) or "").split()))[0]
            print(f"{name:<28} {parent:<10} {counts['stored'] / 1e6:6.1f}M stored "
                  f"{counts['compute'] / 1e6:6.1f}M compute  {doc}")
    else:
        dims = ModelDimensions.model_validate_json(args.dimensions)
        chosen = ([find(args.name)] if args.name else
                  [(f"maribuild.models.{n}", c) for n, c in all_models().items()])
        for p in write([graph(path, cls, dims, args.vocab) for path, cls in chosen], args.out):
            print(p)
        print(f"view with: python -m http.server -d {args.out}  then open http://localhost:8000")
