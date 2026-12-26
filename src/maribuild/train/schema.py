"""JSON records for training.

A TrainingPlan, written by hand, holds shared settings and a list of runs; each
run deep-merges its own fields over the shared ones to give a complete
TrainingSpecification. A specification names a DataEnvironment, a tokeniser and
a model class. Its run directory is ROOT/<environment file stem>/<plan>/<name>-<hash>,
so a changed specification never resumes another one's checkpoint. A run writes a RunRecord when
it finishes. Both round-trip through model_dump_json
and model_validate_json.
"""

from pydantic import BaseModel


class ModelDimensions(BaseModel):
    d_model: int = 384
    n_layers: int = 12                # about 21M non-embedding parameters
    n_heads: int = 6
    context: int = 1024


class OptimiserConfig(BaseModel):
    lr: float = 3e-3                  # peak; cosine decay to a tenth
    warmup: float = 0.02              # fraction of steps
    weight_decay: float = 0.1         # matrices only
    grad_clip: float = 1.0
    batch_tokens: int = 131072        # per step, reached by gradient accumulation
    micro_batch: int = 4              # sequences per forward pass


class TrainingSpecification(BaseModel):
    plan: str                         # the TrainingPlan this run belongs to
    name: str                         # readable prefix of the run directory
    environment: str                  # path to the DataEnvironment JSON
    tokeniser: str
    model: str                        # "module:Class", e.g. "maribuild.models.gpt:GPT"
    init: str | None = None           # path to a base RunRecord
    dimensions: ModelDimensions = ModelDimensions()
    optimiser: OptimiserConfig = OptimiserConfig()
    tokens_per_param: float = 20      # budget = ratio * compute parameters (Chinchilla)
    eval_every: int = 250             # steps between validation and checkpoint
    eval_batches: int = 20            # micro-batches per source per validation
    compile: bool = True              # torch.compile the training loss
    seed: int = 0


class RunRecord(BaseModel):
    run: str                          # ROOT/<environment>/<name>-<hash>
    specification: TrainingSpecification
    environment_id: str
    code_version: str                 # git commit, or "none" outside a repository
    parameters: dict[str, int]        # stored, active, non_embedding, compute, trainable
    tokens: int
    steps: int
    checkpoint: str                   # relative to the run directory
    final: dict[str, float]           # last row of metrics.jsonl


class EvalRecord(BaseModel):
    run: str                          # path to the RunRecord
    environment_id: str
    split: str                        # "test"
    metrics: dict[str, float]         # test_bpb per source and for the weighted mix


def merge(base: dict, override: dict) -> dict:
    """Deep-merge override into base. Nested dicts merge; other values replace."""
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(
            out.get(key), dict) else value
    return out


class TrainingPlan(BaseModel):
    """Shared settings and the runs that change them."""
    name: str
    shared: dict                      # TrainingSpecification fields common to every run
    runs: list[dict]                  # each holds a "name" and the fields it changes

    def specifications(self) -> list[TrainingSpecification]:
        return [TrainingSpecification.model_validate(merge(self.shared, {**run, "plan": self.name}))
                for run in self.runs]
