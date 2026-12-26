"""Checks every architecture must pass. Every model in the registry is checked."""

import json

import pytest
import torch

from maribuild.models.graph import graph, write
from maribuild.models.gpt import GPT, Batch
from maribuild.models.looped import Gated, Looped
from maribuild.models.registry import all_models, find
from tests.conftest import DIMS

MODELS = all_models()
VOCAB = 262


@pytest.fixture(params=list(MODELS.values()), ids=list(MODELS))
def model(request):
    torch.manual_seed(0)
    return request.param(DIMS, VOCAB)


def tokens(n=2):
    return torch.randint(0, VOCAB, (n, DIMS.context))


def test_logits_shape(model):
    assert model(tokens()).shape == (2, DIMS.context, VOCAB)


def test_causal(model):
    """Changing later tokens never changes earlier predictions."""
    model.eval()
    x = tokens()
    y = x.clone()
    t = DIMS.context // 2
    y[:, t:] = torch.randint(0, VOCAB, y[:, t:].shape)
    assert torch.allclose(model(x)[:, :t], model(y)[:, :t], atol=1e-5)


def test_loss_is_finite_and_reaches_every_trainable_parameter(model):
    x = tokens(16)
    loss = model.loss(Batch(x[:, :-1], x[:, 1:], torch.ones_like(x[:, 1:]).float()))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.trainable() if p.requires_grad)


def test_mask_excludes_positions(model):
    model.eval()
    x = tokens()
    batch = Batch(x[:, :-1], x[:, 1:], torch.ones_like(x[:, 1:]).float())
    half = Batch(batch.x, batch.y, batch.mask.clone())
    half.mask[:, : DIMS.context // 2] = 0
    changed = half.y.clone()
    changed[:, : DIMS.context // 2] = (changed[:, : DIMS.context // 2] + 1) % VOCAB
    assert torch.allclose(model.nll(half), model.nll(Batch(half.x, changed, half.mask)))


def test_graph_traces(model):
    g = graph("maribuild.models.x:Y", type(model), DIMS, VOCAB)
    assert g.nodes[-1].shape == [1, DIMS.context, VOCAB]


def test_parameter_counts(model):
    c = model.parameter_counts()
    embedding = (VOCAB + DIMS.context) * DIMS.d_model
    assert c["stored"] == c["non_embedding"] + embedding
    assert c["trainable"] <= c["stored"] and 0 < c["active"] <= c["stored"]
    assert 0 < c["compute"]


def test_registry_finds_models_by_any_name():
    assert find("gpt:GPT") == find("maribuild.models.gpt:GPT") == find("GPT") == ("maribuild.models.gpt:GPT", GPT)
    assert {"gpt:GPT", "gpt:Transformer2017", "moe:MoE", "looped:Looped"} <= set(MODELS)


def test_gated_loop_starts_as_its_unlooped_equivalent():
    torch.manual_seed(0)
    model = Gated(DIMS.model_copy(update={"n_layers": 4}), VOCAB).eval()
    model.prelude = model.coda = 1
    x = model.embed(tokens())
    assert torch.allclose(model.layers(x), GPT.layers(model, x), atol=1e-6)


def test_graph_traces_residuals_blocks_loops_and_parameters(tmp_path):
    dims = DIMS.model_copy(update={"n_layers": 4})
    g = graph("maribuild.models.gpt:GPT", GPT, dims, VOCAB)
    ids = {n.id for n in g.nodes}
    assert all(e.source in ids and e.target in ids for e in g.edges)
    adds = [n for n in g.nodes if n.label == "+"]
    assert len(adds) == 2 * dims.n_layers + 1
    assert all(sum(e.target == a.id for e in g.edges) == 2 for a in adds)
    assert g.nodes[0].op == "input" and g.nodes[-1].op == "output"
    assert g.nodes[-1].shape == [1, dims.context, VOCAB]
    attn = [n for n in g.nodes if n.type == "Attention"]
    assert [n.scope[0][0] for n in attn] == [f"blocks.{i}" for i in range(4)]

    looped = graph("maribuild.models.looped:Looped", Looped, dims, VOCAB)
    assert [m.calls for m in looped.modules.values()] == [1, 3, 3, 1]
    core = [n for n in looped.nodes if n.target == "blocks.1.attn"]
    assert len(core) == 3 and all(n.shared for n in core)
    assert [n.scope[0][1] for n in core] == [0, 1, 2]

    gated = graph("maribuild.models.looped:Gated", Gated, dims, VOCAB)
    gate = [n for n in gated.nodes if n.op == "parameter"]
    assert [(n.target, n.shape) for n in gate] == [("gate", [3, dims.d_model])]

    written = write([g, gated], tmp_path)
    assert [p.name for p in written] == ["gpt.GPT.json", "looped.Gated.json"]
    write([looped], tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["name"] for e in index] == ["gpt.GPT", "looped.Gated", "looped.Looped"]
    assert index[2]["passes"] == 3 and index[1]["bases"] == ["Looped"]
    assert (tmp_path / "viewer.html").exists() and (tmp_path / "index.html").exists()


def test_shared_expert_models():
    from maribuild.models.moe import MoE
    from maribuild.models.shared_experts import ExpertTying, MoRE, UniPool
    dims = DIMS.model_copy(update={"n_layers": 4})
    moe, tied = MoE(dims, VOCAB), ExpertTying(dims, VOCAB)
    expert = sum(p.numel() for p in moe.moe_layers()[0].bank.parameters())
    assert moe.parameter_counts()["stored"] - tied.parameter_counts()["stored"] == 3 * expert
    assert tied.parameter_counts()["compute"] == moe.parameter_counts()["compute"]

    more = MoRE(dims, VOCAB)
    a, b, c, _ = more.moe_layers()
    assert a.bank is b.bank and a.bank is not c.bank and len(a.bank) == 16
    assert a.router is not b.router and a.router.out_features == 16

    pool = UniPool(dims, VOCAB)
    layers = pool.moe_layers()
    assert all(m.bank is layers[0].bank for m in layers) and len(layers[0].bank) == 32
    for m in layers:
        m.usage.copy_(torch.rand(32))
    pool.schedule(0.15)
    owned = torch.stack([m.owned for m in layers])
    assert (owned.sum(1) == 8).all() and (owned.sum(0) == 1).all()
    pool.schedule(0.5)
    pool.train()
    pool(tokens())
    for m, row in zip(layers, owned):
        assert m.counts[~row].sum() == 0


def test_looped_moe_models():
    from maribuild.models.looped_moe import LOOM, Foil
    from maribuild.models.moe import MoE
    loom = LOOM(DIMS, VOCAB)
    layer = loom.moe_layers()[0]
    assert len(layer.routers) == loom.passes and loom.prelude == loom.coda == 0
    foil, moe = Foil(DIMS.model_copy(update={"n_layers": 4}), VOCAB), MoE(DIMS.model_copy(update={"n_layers": 4}), VOCAB)
    bank = lambda m: sum(p.numel() for l in m.moe_layers() for p in l.bank.parameters())
    assert bank(foil) == bank(moe) and len(foil.blocks) == 2
    wider_routers = 4 * DIMS.d_model * 8        # 4 router calls, each scoring 8 more experts
    assert foil.parameter_counts()["compute"] - moe.parameter_counts()["compute"] == wider_routers
    assert len(foil.blocks[0].attns) == 2
