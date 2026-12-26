"""maribuild data build SPECIFICATION [ROOT]
maribuild data report [NAME] [--root ROOT]"""

import argparse
import logging
import os
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm


def main(argv=None):
    parser = argparse.ArgumentParser(prog="maribuild data")
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="build a DataEnvironment")
    b.add_argument("specification", type=Path)
    b.add_argument("root", type=Path, nargs="?", default=Path(".cache/data"),
                   help="data root, shared between environments (default .cache/data)")
    r = commands.add_parser("report", help="report on DataEnvironments")
    r.add_argument("name", nargs="?", help="a specification name or environment file stem")
    r.add_argument("--root", type=Path, default=Path(".cache/data"))
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_CACHE", str(args.root / "hub"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from .build import build                # after HF_HUB_CACHE is set
    from .report import run
    from .schema import DataSpecification

    with logging_redirect_tqdm():
        if args.command == "build":
            print(build(DataSpecification.model_validate_json(args.specification.read_text()),
                        args.root))
        else:
            run(args.root, args.name)
