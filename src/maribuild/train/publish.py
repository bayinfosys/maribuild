"""Packages of finished runs, in the Hugging Face folder layout.

maribuild train publish PLAN writes each finished run of a plan to
.cache/dist/<environment>/<plan>/<run>-<hash>/:

    config.json         the model's configuration
    model.safetensors   weights only, no optimiser state
    tokenizer files     where the tokeniser has a Hugging Face form
    README.md           a model card generated from the run's records
    graph.json          the model's data-flow graph, for the viewer
    provenance/         specification.json, run.json, eval.json, the DataEnvironment
    manifest.json       every other file with its size and SHA-256

The baseline GPT is written as a standard GPT2LMHeadModel, so transformers
loads it with no code from the package. Every other model is written with a
config naming its class in this package; models.load_package reads it back.
No package contains code, so a package from an untrusted source carries only
tensors and JSON.
"""

import hashlib
import json
import shutil
from pathlib import Path

import torch
from pydantic import BaseModel
from safetensors.torch import save_file, save_model

from maribuild.data.schema import DataEnvironment
from maribuild.data.sources import SOURCES
from maribuild.models.gpt import GPT
from maribuild.models.graph import graph
from .loop import load_class, run_dir
from .schema import RunRecord, TrainingPlan

SPECIAL_STRINGS = {"eot": "<|eot|>", "pad": "<|pad|>", "system": "<|system|>",
                   "user": "<|user|>", "assistant": "<|assistant|>", "end_turn": "<|end_turn|>"}


class FileEntry(BaseModel):
    path: str
    bytes: int
    sha256: str


class Manifest(BaseModel):
    name: str                         # <plan>/<run>
    model: str                        # import path of the model class
    format: str                       # "gpt2" or "architectures"
    environment_id: str
    code_version: str
    files: list[FileEntry]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def gpt2_state(model: GPT) -> dict[str, torch.Tensor]:
    """Our GPT's weights under GPT2LMHeadModel's names. GPT-2 stores its
    projections as Conv1D, (in, out), so our Linear weights are transposed."""
    out = {"transformer.wte.weight": model.tokens.weight,
           "transformer.wpe.weight": model.positions.weight,
           "transformer.ln_f.weight": model.norm.weight, "transformer.ln_f.bias": model.norm.bias}
    parts = {"ln_1": "norm1", "ln_2": "norm2", "attn.c_attn": "attn.qkv", "attn.c_proj": "attn.out",
             "mlp.c_fc": "mlp.up", "mlp.c_proj": "mlp.down"}
    state = model.state_dict()
    for i in range(len(model.blocks)):
        for theirs, ours in parts.items():
            w, b = state[f"blocks.{i}.{ours}.weight"], state[f"blocks.{i}.{ours}.bias"]
            out[f"transformer.h.{i}.{theirs}.weight"] = w.t() if "ln" not in theirs else w
            out[f"transformer.h.{i}.{theirs}.bias"] = b
    return {k: v.detach().contiguous().cpu() for k, v in out.items()}


def gpt2_config(model: GPT, vocab_size: int, specials: dict[str, int]) -> dict:
    d = model.dims
    return {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "vocab_size": vocab_size,
            "n_positions": d.context, "n_embd": d.d_model, "n_layer": d.n_layers,
            "n_head": d.n_heads, "n_inner": None, "activation_function": "gelu",
            "resid_pdrop": 0.0, "embd_pdrop": 0.0, "attn_pdrop": 0.0, "layer_norm_epsilon": 1e-5,
            "initializer_range": 0.02, "tie_word_embeddings": True,
            "bos_token_id": specials["eot"], "eos_token_id": specials["eot"],
            "pad_token_id": specials["pad"]}


def write_tokenizer(name: str, folder: Path) -> bool:
    """Write Hugging Face tokenizer files where the tokeniser has a Hugging Face
    form: GPT-2's BPE (fetched from the Hub's gpt2 repository) with our special
    tokens appended in the same order and ids."""
    if name != "tiktoken_gpt2":
        return False
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_STRINGS.values())})
    tok.eos_token, tok.bos_token, tok.pad_token = (SPECIAL_STRINGS["eot"],) * 2 + (SPECIAL_STRINGS["pad"],)
    tok.save_pretrained(folder)
    return True


def card(spec, record: RunRecord, evaluation: dict, env: DataEnvironment, fmt: str,
         doc: str, tokenizer: bool) -> str:
    sources = [SOURCES[s.name] for s in env.specification.sources]
    datasets = [getattr(s, "repo", s.name) for s in sources]
    p = record.parameters
    final = record.final
    lines = ["---", "license: other", "license_name: see-training-data",
             f"library_name: {'transformers' if fmt == 'gpt2' else 'architectures'}",
             "pipeline_tag: text-generation", "tags:", "  - research", "  - small",
             f"  - {spec.model.split(':')[-1].lower()}", "datasets:",
             *[f"  - {d}" for d in datasets], "---", "",
             f"# {spec.plan}/{spec.name}", "",
             f"A small research model from the Bay Information Systems architectures repository: "
             f"`{spec.model}`.", "", " ".join(doc.split()), "",
             "## Parameters", "",
             f"{p['stored'] / 1e6:.1f}M stored, {p['active'] / 1e6:.1f}M active, "
             f"{p['non_embedding'] / 1e6:.1f}M non-embedding, {p['compute'] / 1e6:.1f}M compute "
             f"(non-embedding parameters per token, counted once per use). "
             f"Width {spec.dimensions.d_model}, {spec.dimensions.n_layers} layers, "
             f"{spec.dimensions.n_heads} heads, context {spec.dimensions.context}.", "",
             "## Training", "",
             f"{record.tokens / 1e6:.0f}M tokens in {record.steps} steps "
             f"({spec.tokens_per_param:g} tokens per compute parameter), tokeniser `{spec.tokeniser}`, "
             f"code version `{record.code_version}`, data environment `{env.id[:12]}`.", "",
             "| Source | Dataset | Licence | Weight |", "|---|---|---|---|",
             *[f"| {s.name} | {d} | {env.sources[s.name].licence} | {s.weight} |"
               for s, d in zip(env.specification.sources, datasets)], "",
             "The licences above govern the training data; check their attribution and "
             "share-alike terms before redistributing this model.", "",
             "## Results", "",
             "Bits per byte (lower is better):", "",
             "| Split | Mix | " + " | ".join(s.name for s in env.specification.sources) + " |",
             "|---|---|" + "---|" * len(sources),
             "| validation | " + f"{final.get('val_bpb', float('nan')):.4f} | " +
             " | ".join(f"{final.get('val_bpb/' + s.name, float('nan')):.4f}"
                        for s in env.specification.sources) + " |"]
    if evaluation:
        lines.append("| test | " + f"{evaluation['test_bpb']:.4f} | " +
                     " | ".join(f"{evaluation['test_bpb/' + s.name]:.4f}"
                                for s in env.specification.sources) + " |")
    lines += ["", "## Loading", ""]
    if fmt == "gpt2":
        lines += ["```python", "from transformers import AutoModelForCausalLM, AutoTokenizer",
                  "model = AutoModelForCausalLM.from_pretrained(PATH)"]
        lines += ["tokenizer = AutoTokenizer.from_pretrained(PATH)", "```"] if tokenizer else ["```"]
    else:
        lines += ["This architecture is not part of transformers. Install the architectures "
                  "package from its repository, then:", "", "```python",
                  "from maribuild.models import load_package", "model = load_package(PATH)", "```"]
    if not tokenizer:
        lines += ["", f"The package has no tokenizer files. Tokeniser `{spec.tokeniser}` gives the "
                  f"base vocabulary ids from 0, then these special tokens: "
                  + ", ".join(f"{k} = {v}" for k, v in env.tokenisers[spec.tokeniser].specials.items()) + "."]
    lines += ["", "This package holds weights and JSON only; it contains no code."]
    return "\n".join(line for line in lines if line is not None) + "\n"


def publish_run(spec, root: Path, out: Path) -> Path:
    run = run_dir(spec, root)
    record = RunRecord.model_validate_json((run / "run.json").read_text())
    env_path = Path(spec.environment)
    env = DataEnvironment.model_validate_json(env_path.read_text())
    if env.id != record.environment_id:
        raise ValueError(f"{spec.name} trained on environment {record.environment_id[:12]}, "
                         f"but {env_path} is {env.id[:12]}")
    info = env.tokenisers[spec.tokeniser]
    cls = load_class(spec.model)
    model = cls(spec.dimensions, info.vocab_size)
    model.load_state_dict(torch.load(run / record.checkpoint, map_location="cpu",
                                     weights_only=False)["model"])
    model.eval()

    folder = out / env_path.stem / spec.plan / run.name
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "provenance").mkdir(parents=True)
    fmt = "gpt2" if cls is GPT else "architectures"
    if fmt == "gpt2":
        save_file(gpt2_state(model), folder / "model.safetensors", metadata={"format": "pt"})
        config = gpt2_config(model, info.vocab_size, info.specials)
    else:
        save_model(model, str(folder / "model.safetensors"), metadata={"format": "pt"})
        config = {"architectures": [spec.model], "library": "architectures",
                  "dimensions": spec.dimensions.model_dump(), "vocab_size": info.vocab_size,
                  "tokeniser": spec.tokeniser, "specials": info.specials}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": info.specials["eot"], "eos_token_id": info.specials["eot"],
         "pad_token_id": info.specials["pad"]}, indent=2))
    tokenizer = write_tokenizer(spec.tokeniser, folder)
    evaluation = (json.loads((run / "eval.json").read_text())["metrics"]
                  if (run / "eval.json").exists() else {})
    (folder / "README.md").write_text(card(spec, record, evaluation, env, fmt,
                                           cls.__doc__ or "", tokenizer))
    (folder / "graph.json").write_text(
        graph(spec.model, cls, spec.dimensions, info.vocab_size).model_dump_json())
    for name in ("specification.json", "run.json", "eval.json"):
        if (run / name).exists():
            shutil.copy(run / name, folder / "provenance" / name)
    shutil.copy(env_path, folder / "provenance" / "data_environment.json")

    files = [FileEntry(path=str(p.relative_to(folder)), bytes=p.stat().st_size, sha256=sha256(p))
             for p in sorted(folder.rglob("*")) if p.is_file()]
    manifest = Manifest(name=f"{spec.plan}/{spec.name}", model=spec.model, format=fmt,
                        environment_id=env.id, code_version=record.code_version, files=files)
    (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return folder


def publish_plan(plan: TrainingPlan, root: Path, out: Path, run: str | None = None) -> list[Path]:
    folders = []
    for spec in plan.specifications():
        if run and spec.name != run:
            continue
        if (run_dir(spec, root) / "run.json").exists():
            folders.append(publish_run(spec, root, out))
    return folders
