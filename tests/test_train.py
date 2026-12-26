import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from maribuild.data import DataEnvironment
from maribuild.train import RunRecord, TrainingPlan, train, train_plan
from maribuild.train.loop import run_dir
from maribuild.train.batches import Batches


def rows(record):
    """Validation rows without their wall-clock fields."""
    return [{k: v for k, v in json.loads(line).items() if k not in ("time", "elapsed")}
            for line in open(Path(record.run) / "metrics.jsonl")]


def test_validation_loss_falls(spec, tmp_path):
    import maribuild
    record = train(spec, tmp_path)
    assert record.code_version == maribuild.__version__
    history = rows(record)
    assert record.steps == history[-1]["step"]
    assert history[-1]["val_bpb"] < 0.8 * history[0]["val_bpb"]
    assert RunRecord.model_validate_json((Path(record.run) / "run.json").read_text()) == record


def test_run_directory_follows_environment_name_and_specification(spec, tmp_path, env_path):
    a = run_dir(spec, tmp_path)
    b = run_dir(spec.model_copy(update={"seed": 1}), tmp_path)
    assert a.parent == b.parent == tmp_path / env_path.stem / "test"
    assert a.name.startswith("test-") and a != b


def test_step_log_has_one_row_per_step(spec, tmp_path):
    record = train(spec, tmp_path)
    steps = [json.loads(line) for line in open(Path(record.run) / "steps.jsonl")]
    assert [r["step"] for r in steps] == list(range(1, record.steps + 1))
    assert all(r["tokens_per_second"] > 0 and r["epochs"] > 0 for r in steps)
    assert all(a["elapsed"] < b["elapsed"] and a["time"] <= b["time"] for a, b in zip(steps, steps[1:]))


def test_resume_matches_an_uninterrupted_run(spec, tmp_path):
    whole = train(spec, tmp_path / "whole")
    train(spec, tmp_path / "split", stop=20)
    assert not (run_dir(spec, tmp_path / "split") / "run.json").exists()
    split = train(spec, tmp_path / "split")
    a = torch.load(Path(whole.run) / "checkpoint.pt", weights_only=False)["model"]
    b = torch.load(Path(split.run) / "checkpoint.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert rows(whole) == rows(split)
    steps = [json.loads(line) for line in open(Path(split.run) / "steps.jsonl")]
    assert [r["step"] for r in steps] == list(range(1, split.steps + 1))
    assert all(a["elapsed"] < b["elapsed"] for a, b in zip(steps, steps[1:]))


def test_post_norm_variant_trains(spec, tmp_path):
    record = train(spec.model_copy(update={"model": "maribuild.models.gpt:Transformer2017"}), tmp_path)
    assert np.isfinite(record.final["val_bpb"])


def test_init_loads_a_base_run(spec, tmp_path):
    base = train(spec, tmp_path)
    child = spec.model_copy(update={"name": "child", "tokens_per_param": 0.04,
                                      "init": str(Path(base.run) / "run.json")})
    record = train(child, tmp_path)
    assert record.final["val_bpb"] < 1.1 * base.final["val_bpb"]


def test_weights_set_source_frequency(env_path):
    env = DataEnvironment.model_validate_json(env_path.read_text())
    batches = Batches(env, env_path.parent, "bytes", "train", 32, seed=0)
    draws = batches.rng.choice(batches.names, size=20000, p=batches.p)
    assert abs((draws == "toy").mean() - 0.75) < 0.02


def test_corrupt_token_file_is_refused(spec, env_path, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(env_path.parent, copy)
    env = DataEnvironment.model_validate_json(env_path.read_text())
    target = copy / env.shards["train"]["toy"]["bytes"].path
    data = bytearray(target.read_bytes())
    data[0] ^= 1
    target.write_bytes(data)
    with pytest.raises(ValueError, match="hash"):
        train(spec.model_copy(update={"environment": str(copy / env_path.name)}), tmp_path)


def test_plan_merges_runs_over_shared_settings(spec):
    shared = spec.model_dump(exclude={"plan", "name"})
    plan = TrainingPlan(name="p", shared=shared, runs=[
        {"name": "a"},
        {"name": "b", "dimensions": {"n_layers": 3}, "optimiser": {"lr": 1e-3}}])
    a, b = plan.specifications()
    assert a.plan == b.plan == "p" and (a.name, b.name) == ("a", "b")
    assert a.dimensions == spec.dimensions
    assert b.dimensions.n_layers == 3 and b.dimensions.d_model == spec.dimensions.d_model
    assert b.optimiser.lr == 1e-3 and b.optimiser.micro_batch == spec.optimiser.micro_batch


def test_plan_trains_each_run_once(spec, tmp_path):
    shared = spec.model_dump(exclude={"plan", "name"})
    plan = TrainingPlan(name="p", shared=shared, runs=[
        {"name": "gpt"}, {"name": "post-norm", "model": "maribuild.models.gpt:Transformer2017"}])
    first = train_plan(plan, tmp_path)
    mtimes = [(Path(r.run) / "checkpoint.pt").stat().st_mtime for r in first]
    again = train_plan(plan, tmp_path)
    assert again == first
    assert mtimes == [(Path(r.run) / "checkpoint.pt").stat().st_mtime for r in again]


@pytest.mark.parametrize("model", ["maribuild.models.shared_experts:UniPool", "maribuild.models.looped_moe:LOOM",
                                   "maribuild.models.looped_moe:Foil", "maribuild.models.looped:Inkling2Mini"])
def test_newer_models_train(spec, tmp_path, model):
    record = train(spec.model_copy(update={"model": model, "name": model}), tmp_path)
    assert np.isfinite(record.final["val_bpb"]) and "expert_entropy" in record.final


def test_evaluate_and_compare_a_plan(spec, tmp_path):
    from maribuild.train.evaluate import compare_plan, evaluate_plan, summary
    shared = spec.model_dump(exclude={"plan", "name"})
    plan = TrainingPlan(name="p", shared=shared, runs=[
        {"name": "gpt"}, {"name": "moe", "model": "maribuild.models.moe:MoE"}])
    train_plan(plan, tmp_path)
    records = evaluate_plan(plan, tmp_path)
    assert len(records) == 2 and all(0 < r.metrics["test_bpb"] < 10 for r in records)
    assert evaluate_plan(plan, tmp_path) == records
    out = compare_plan(plan, tmp_path)
    table = json.loads((out / "comparison.json").read_text())
    assert [r["run"] for r in table] == ["gpt", "moe"]
    assert all("test_bpb/toy" in r and r["parameters_compute"] > 0 for r in table)
    assert (out / "curves.csv").read_text().startswith("run,")
    assert "moe" in summary(out)


def test_evaluate_refuses_another_environment(spec, tmp_path, env_path):
    from maribuild.train.evaluate import evaluate_plan
    shared = spec.model_dump(exclude={"plan", "name"})
    plan = TrainingPlan(name="p", shared=shared, runs=[{"name": "gpt"}])
    (record,) = train_plan(plan, tmp_path)
    run = Path(record.run) / "run.json"
    run.write_text(run.read_text().replace(record.environment_id, "0" * 64))
    with pytest.raises(ValueError, match="trained on environment"):
        evaluate_plan(plan, tmp_path)


def test_publish_gpt_as_gpt2_and_others_as_packages(spec, tmp_path):
    from transformers import GPT2LMHeadModel
    from maribuild.models import load_package
    from maribuild.models.gpt import GPT
    from maribuild.models.moe import MoE
    from maribuild.train.publish import Manifest, publish_plan, sha256
    shared = spec.model_dump(exclude={"plan", "name"})
    plan = TrainingPlan(name="p", shared=shared, runs=[
        {"name": "gpt"}, {"name": "moe", "model": "maribuild.models.moe:MoE"}])
    records = train_plan(plan, tmp_path / "models")
    gpt_dir, moe_dir = publish_plan(plan, tmp_path / "models", tmp_path / "dist")
    assert gpt_dir.parent.parent.parent == tmp_path / "dist"

    x = torch.randint(0, 262, (2, spec.dimensions.context))
    ours = GPT(spec.dimensions, 262)
    ours.load_state_dict(torch.load(Path(records[0].run) / "checkpoint.pt", weights_only=False)["model"])
    theirs = GPT2LMHeadModel.from_pretrained(gpt_dir).eval()
    with torch.no_grad():
        assert torch.allclose(ours.eval()(x), theirs(x).logits, atol=1e-4)

    moe = MoE(spec.dimensions, 262)
    moe.load_state_dict(torch.load(Path(records[1].run) / "checkpoint.pt", weights_only=False)["model"])
    with torch.no_grad():
        assert torch.allclose(moe.eval()(x), load_package(moe_dir)(x), atol=1e-5)

    for folder in (gpt_dir, moe_dir):
        manifest = Manifest.model_validate_json((folder / "manifest.json").read_text())
        assert {"config.json", "model.safetensors", "README.md", "graph.json",
                "provenance/run.json", "provenance/data_environment.json"} <= {f.path for f in manifest.files}
        assert all(sha256(folder / f.path) == f.sha256 for f in manifest.files)
        assert not list(folder.rglob("*.py")) and "license: other" in (folder / "README.md").read_text()

