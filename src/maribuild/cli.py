"""maribuild: build, train, compare and package small language models.

    maribuild data build|report ...
    maribuild train run|evaluate|compare|publish ...
    maribuild models list|inspect ...
"""

import sys

GROUPS = {
    "data": ("maribuild.data.cli", "build DataEnvironments and report on them"),
    "train": ("maribuild.train.cli", "train, evaluate, compare and package the runs of a plan"),
    "models": ("maribuild.models.cli", "list the architectures and draw their graphs"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in GROUPS:
        print(__doc__.strip() + "\n")
        for name, (_, text) in GROUPS.items():
            print(f"  {name:<8}{text}")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    import importlib
    importlib.import_module(GROUPS[argv[0]][0]).main(argv[1:])
