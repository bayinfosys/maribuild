"""maribuild train run PLAN [--root ROOT]
maribuild train evaluate PLAN [--root ROOT]
maribuild train compare PLAN [--root ROOT]
maribuild train publish PLAN [--run NAME] [--root ROOT] [--out DIST]"""

import argparse
import logging
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm


def main(argv=None):
    parser = argparse.ArgumentParser(prog="maribuild train")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "train every run in a plan, resuming unfinished ones"),
                       ("evaluate", "score each finished run on the test split"),
                       ("compare", "tabulate a plan's runs and write comparison and curve CSVs"),
                       ("publish", "package finished runs in the Hugging Face layout")):
        c = commands.add_parser(name, help=text)
        c.add_argument("plan", type=Path, help="a TrainingPlan JSON file")
        c.add_argument("--root", type=Path, default=Path(".cache/models"),
                       help="model root (default .cache/models)")
        if name == "publish":
            c.add_argument("--run", help="one run's name (default every finished run)")
            c.add_argument("--out", type=Path, default=Path(".cache/dist"),
                           help="package root (default .cache/dist)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from .evaluate import compare_plan, evaluate_plan, summary
    from .loop import train_plan
    from .schema import TrainingPlan

    plan = TrainingPlan.model_validate_json(args.plan.read_text())
    with logging_redirect_tqdm():
        if args.command == "run":
            for record in train_plan(plan, args.root):
                print(Path(record.run) / "run.json")
        elif args.command == "evaluate":
            evaluate_plan(plan, args.root)
            print(summary(compare_plan(plan, args.root)))
        elif args.command == "publish":
            from .publish import publish_plan
            for folder in publish_plan(plan, args.root, args.out, args.run):
                print(folder)
        else:
            out = compare_plan(plan, args.root)
            print(summary(out))
            print(f"\nwrote {out / 'comparison.csv'} and {out / 'curves.csv'}")
