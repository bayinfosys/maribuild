"""Evaluation and comparison of a plan's runs.

evaluate scores each finished run on the whole test split of the
DataEnvironment it trained on, in consecutive windows of the model's context
(the first token of each window is predicted without context), and writes
eval.json beside run.json. A run whose environment id differs from the
environment file it names is refused.

compare collects every run in a plan into ROOT/<environment>/<plan>/:
comparison.json and comparison.csv (one row per run) and curves.csv (one row
per validation of every run), ready for a spreadsheet or a plotting library.
"""

import csv
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from maribuild.data.schema import DataEnvironment
from .loop import load_class, run_dir
from .schema import EvalRecord, RunRecord, TrainingPlan

log = logging.getLogger(__name__)


@torch.no_grad()
def test_bpb(model, env: DataEnvironment, root: Path, tokeniser: str, context: int,
             batch: int, device) -> dict[str, float]:
    out, weights = {}, {s.name: s.weight for s in env.specification.sources}
    for source, shards in env.shards["test"].items():
        shard = shards[tokeniser]
        tokens = np.memmap(root / shard.path, dtype=shard.dtype, mode="r")
        starts = list(range(0, len(tokens) - context - 1, context))
        nats = 0.0
        for i in tqdm(range(0, len(starts), batch), desc=f"test {source}", leave=False):
            idx = starts[i:i + batch]
            x = torch.from_numpy(np.stack([tokens[s:s + context] for s in idx]).astype(np.int64)).to(device)
            y = torch.from_numpy(np.stack([tokens[s + 1:s + context + 1] for s in idx]).astype(np.int64)).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x)
            nats += torch.nn.functional.cross_entropy(
                logits.flatten(0, 1).float(), y.flatten(), reduction="sum").item()
        n = len(starts) * context
        out[f"test_bpb/{source}"] = nats / n / math.log(2) / (shard.bytes / shard.tokens)
        out[f"test_tokens/{source}"] = n
    total = sum(weights[s] for s in env.shards["test"])
    out["test_bpb"] = sum(weights[s] / total * out[f"test_bpb/{s}"] for s in env.shards["test"])
    return out


def evaluate_plan(plan: TrainingPlan, root: Path) -> list[EvalRecord]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for spec in plan.specifications():
        run = run_dir(spec, root)
        done, finished = run / "eval.json", run / "run.json"
        if done.exists():
            log.info("%s: evaluated", spec.name)
            records.append(EvalRecord.model_validate_json(done.read_text()))
            continue
        if not finished.exists():
            log.info("%s: not finished, skipped", spec.name)
            continue
        record = RunRecord.model_validate_json(finished.read_text())
        env_path = Path(spec.environment)
        env = DataEnvironment.model_validate_json(env_path.read_text())
        if env.id != record.environment_id:
            raise ValueError(f"{spec.name} trained on environment {record.environment_id[:12]}, "
                             f"but {env_path} is {env.id[:12]}")
        vocab = env.tokenisers[spec.tokeniser].vocab_size
        model = load_class(spec.model)(spec.dimensions, vocab)
        model.load_state_dict(torch.load(run / record.checkpoint, map_location="cpu",
                                         weights_only=False)["model"])
        model.to(device).eval()
        log.info("%s: evaluating on the test split", spec.name)
        metrics = test_bpb(model, env, env_path.parent, spec.tokeniser, spec.dimensions.context,
                           spec.optimiser.micro_batch, device)
        result = EvalRecord(run=str(finished), environment_id=env.id, split="test",
                            metrics=metrics)
        done.write_text(result.model_dump_json(indent=2))
        log.info("%s: test_bpb %.4f", spec.name, metrics["test_bpb"])
        records.append(result)
    return records


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def compare_plan(plan: TrainingPlan, root: Path) -> Path:
    table, curves, out = [], [], None
    for spec in plan.specifications():
        run = run_dir(spec, root)
        out = run.parent
        metrics, steps = rows(run / "metrics.jsonl"), rows(run / "steps.jsonl")
        if not metrics:
            continue
        record = (RunRecord.model_validate_json((run / "run.json").read_text())
                  if (run / "run.json").exists() else None)
        evaluation = (EvalRecord.model_validate_json((run / "eval.json").read_text()).metrics
                      if (run / "eval.json").exists() else {})
        last = metrics[-1]
        speeds = [s["tokens_per_second"] for s in steps[10:]] or [float("nan")]
        row = {"run": spec.name, "model": spec.model, "finished": record is not None,
               **{f"parameters_{k}": v for k, v in (record.parameters if record else {}).items()},
               "steps": last["step"], "tokens": last["tokens"],
               "hours": steps[-1]["elapsed"] / 3600 if steps else float("nan"),
               "tokens_per_second": float(np.median(speeds)),
               **{k: v for k, v in last.items() if k.startswith("val_bpb")},
               **evaluation}
        table.append(row)
        for m in metrics:
            curves.append({"run": spec.name, **{k: v for k, v in m.items()
                                                if k in ("step", "tokens", "elapsed", "loss")
                                                or k.startswith("val_bpb")}})
    if out is None or not table:
        raise SystemExit(f"no runs of plan {plan.name} have validation rows yet")
    (out / "comparison.json").write_text(json.dumps(table, indent=2))
    for name, data in (("comparison.csv", table), ("curves.csv", curves)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    return out


def summary(path: Path) -> str:
    table = json.loads((path / "comparison.json").read_text())
    lines = [f"{'run':<20} {'compute':>8} {'tokens':>8} {'hours':>6} {'tok/s':>8} {'val_bpb':>8} {'test_bpb':>8}"]
    for r in table:
        compute = r.get("parameters_compute")
        lines.append(f"{r['run']:<20} {(f'{compute / 1e6:.1f}M' if compute else '-'):>8} "
                     f"{r['tokens'] / 1e6:7.0f}M {r['hours']:6.2f} {r['tokens_per_second']:8.0f} "
                     f"{r.get('val_bpb', float('nan')):8.4f} {r.get('test_bpb', float('nan')):8.4f}"
                     + ("" if r["finished"] else "  (running)"))
    return "\n".join(lines)
