"""One training loop for every model and every stage.

A run directory, ROOT/<environment file stem>/<plan>/<name>-<hash>, holds
specification.json, steps.jsonl (one row per step), metrics.jsonl (one row
per validation), checkpoint.pt and, once finished, run.json (the RunRecord).
A progress bar shows when stderr is a terminal. Rerunning a specification resumes from checkpoint.pt with model,
optimiser, sampler and torch RNG state restored.
"""

import hashlib
import importlib
import json
import logging
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from maribuild.data.build import sha256
from maribuild.data.schema import DataEnvironment
from .batches import Batches
from .schema import RunRecord, TrainingPlan, TrainingSpecification

log = logging.getLogger(__name__)


def load_class(path: str):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def load_environment(path: Path, tokeniser: str) -> DataEnvironment:
    """Read a DataEnvironment and check the hashes of one tokeniser's files."""
    env = DataEnvironment.model_validate_json(path.read_text())
    log.info("checking %s hashes in %s", tokeniser, path.name)
    for split in env.shards.values():
        for shards in split.values():
            shard = shards[tokeniser]
            if sha256(path.parent / shard.path) != shard.sha256:
                raise ValueError(f"{shard.path} does not match its recorded hash")
    return env


def code_version() -> str:
    out = subprocess.run(["git", "describe", "--always", "--dirty"],
                         capture_output=True, text=True, cwd=Path(__file__).parent)
    return out.stdout.strip() or "none"


@torch.no_grad()
def evaluate(model, val: Batches, batches: int, micro: int, device, amp) -> dict:
    """Validation bits per byte for each source and for the weighted mix."""
    model.eval()
    val.reset()
    out = {}
    for name in val.names:
        with amp():
            nats = np.mean([model.nll(val.sample(micro, device, source=name)).item()
                            for _ in range(batches)])
        out[f"val_bpb/{name}"] = nats / math.log(2) / val.bytes_per_token[name]
    out["val_bpb"] = float(sum(p * out[f"val_bpb/{n}"] for n, p in zip(val.names, val.p)))
    model.train()
    return out


def save(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


def run_dir(spec: TrainingSpecification, root: Path) -> Path:
    digest = hashlib.sha256(spec.model_dump_json().encode()).hexdigest()
    return root / Path(spec.environment).stem / spec.plan / f"{spec.name}-{digest[:12]}"


def truncate(path: Path, step: int):
    """Drop rows written after the checkpoint a run resumes from."""
    if path.exists():
        rows = [line for line in path.open() if json.loads(line)["step"] <= step]
        path.write_text("".join(rows))


def train(spec: TrainingSpecification, root: Path = Path(".cache/models"),
          stop: int | None = None) -> RunRecord:
    """Train to the token budget, or until step `stop`. Returns the RunRecord."""
    run = run_dir(spec, root)
    run.mkdir(parents=True, exist_ok=True)
    (run / "specification.json").write_text(spec.model_dump_json(indent=2))
    log.info("run %s", run)

    env_path = Path(spec.environment)
    env = load_environment(env_path, spec.tokeniser)
    vocab = env.tokenisers[spec.tokeniser].vocab_size
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    def amp():
        return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")

    torch.manual_seed(spec.seed)
    model = load_class(spec.model)(spec.dimensions, vocab)
    if spec.init:
        base = RunRecord.model_validate_json(Path(spec.init).read_text())
        if base.specification.tokeniser != spec.tokeniser:
            raise ValueError("the base run used a different tokeniser")
        model.load_base(torch.load(Path(spec.init).parent / base.checkpoint,
                                   map_location="cpu")["model"])
    model.to(device)
    counts = model.parameter_counts()
    loss_fn = torch.compile(model.loss) if spec.compile else model.loss

    o, T = spec.optimiser, spec.dimensions.context
    accum = max(1, o.batch_tokens // (o.micro_batch * T))
    step_tokens = accum * o.micro_batch * T
    steps = math.ceil(spec.tokens_per_param * counts["compute"] / step_tokens)
    warm = max(1, int(o.warmup * steps))

    def lr_at(step):
        if step < warm:
            return o.lr * (step + 1) / warm
        progress = (step - warm) / max(1, steps - warm)
        return o.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

    params = [p for p in model.trainable() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": o.weight_decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=o.lr, betas=(0.9, 0.95), fused=device == "cuda")

    root = env_path.parent
    train_batches = Batches(env, root, spec.tokeniser, "train", T, spec.seed)
    val = Batches(env, root, spec.tokeniser, "val", T, spec.seed)

    def epochs(step):
        """Passes over each source's training tokens, at the expected sampling rate."""
        return {n: float(step * step_tokens * p / len(train_batches.tokens[n]))
                for n, p in zip(train_batches.names, train_batches.p)}

    step, checkpoint = 0, run / "checkpoint.pt"
    steps_log, metrics = run / "steps.jsonl", run / "metrics.jsonl"
    if checkpoint.exists():
        c = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["optimiser"])
        train_batches.rng.bit_generator.state = c["sampler"]
        torch.set_rng_state(c["torch"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(c["cuda"])
        step = c["step"]
        log.info("resumed at step %d", step)
    truncate(steps_log, step)
    truncate(metrics, step)
    log.info("%s on %s: %s parameters", spec.model, device, counts)
    log.info("%d steps of %d tokens (%d micro-batches of %d), %.2f epochs per source: %s",
             steps, step_tokens, accum, o.micro_batch, max(epochs(steps).values()),
             {n: round(float(e), 2) for n, e in epochs(steps).items()})

    row, start = {}, time.perf_counter()
    elapsed_total = json.loads(steps_log.read_text().splitlines()[-1]).get("elapsed", 0.0) \
        if steps_log.exists() and steps_log.stat().st_size else 0.0
    bar = tqdm(total=steps, initial=step, unit="step", dynamic_ncols=True, disable=None)
    while step < steps and step != stop:
        model.schedule(step / steps)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss = torch.zeros((), device=device)
        for _ in range(accum):
            with amp():
                part = loss_fn(train_batches.sample(o.micro_batch, device)) / accum
            part.backward()
            loss += part.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, o.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        elapsed = time.perf_counter() - start
        start += elapsed
        elapsed_total += elapsed
        line = {"step": step, "time": time.time(), "elapsed": elapsed_total,
                "step_seconds": elapsed, "tokens": step * step_tokens, "loss": loss.item(),
                "lr": lr_at(step - 1), "grad_norm": norm.item(),
                "tokens_per_second": step_tokens / elapsed,
                "epochs": max(epochs(step).values())}
        with steps_log.open("a") as f:
            f.write(json.dumps(line) + "\n")
        bar.update()
        bar.set_postfix(loss=f"{line['loss']:.3f}", val_bpb=f"{row.get('val_bpb', float('nan')):.3f}",
                        tok_s=f"{line['tokens_per_second']:,.0f}", epoch=f"{line['epochs']:.2f}")

        if step % spec.eval_every == 0 or step == steps:
            row = {"step": step, "time": line["time"], "elapsed": elapsed_total,
                   "tokens": step * step_tokens, "loss": line["loss"],
                   **evaluate(model, val, spec.eval_batches, o.micro_batch, device, amp),
                   **{f"epochs/{n}": e for n, e in epochs(step).items()},
                   **model.stats()}
            with metrics.open("a") as f:
                f.write(json.dumps(row) + "\n")
            log.info("step %d/%d  loss %.3f  val_bpb %.3f  %.0f tokens/s",
                     step, steps, row["loss"], row["val_bpb"], line["tokens_per_second"])
            save(checkpoint, {"model": model.state_dict(), "optimiser": opt.state_dict(),
                              "sampler": train_batches.rng.bit_generator.state,
                              "torch": torch.get_rng_state(),
                              "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                              "step": step})
            start = time.perf_counter()
    bar.close()

    record = RunRecord(run=str(run), specification=spec, environment_id=env.id,
                       code_version=code_version(), parameters=counts,
                       tokens=step * step_tokens, steps=step,
                       checkpoint=checkpoint.name, final=row)
    if step == steps:
        (run / "run.json").write_text(record.model_dump_json(indent=2))
    return record


def train_plan(plan: TrainingPlan, root: Path = Path(".cache/models")) -> list[RunRecord]:
    """Train every run in order. Finished runs are read back, not retrained."""
    specs = plan.specifications()
    records = []
    for i, spec in enumerate(specs, 1):
        finished = run_dir(spec, root) / "run.json"
        log.info("plan %s: run %d of %d, %s", plan.name, i, len(specs), spec.name)
        if finished.exists():
            log.info("%s: done", spec.name)
            records.append(RunRecord.model_validate_json(finished.read_text()))
        else:
            records.append(train(spec, root))
    return records
