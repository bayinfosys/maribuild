"""Data-flow graphs of models, for the viewer.

torch.fx traces one forward pass into a graph of operations. Attention, MLP
and MoE layers and torch's own modules (Linear, LayerNorm, Embedding) stay
single nodes; the additions between them, which form the residual
connections, become nodes with two inputs. Each node records the blocks it
ran inside (its scope), so the viewer can draw a box around each block call or
collapse it into one node. Python loops unroll, so a looped core appears once
per pass, and nodes of a module used more than once are marked shared. Shapes
come from running the traced graph on a batch of one.
"""

import operator
from pathlib import Path

import torch
import torch.fx as fx
from pydantic import BaseModel
from torch.fx.passes.shape_prop import ShapeProp

from .gpt import MLP, Attention
from .moe import MoELayer

PAGES = [Path(__file__).with_name("viewer.html"), Path(__file__).with_name("index.html")]
LEAVES = (Attention, MLP, MoELayer)
SYMBOLS = {operator.add: "+", torch.add: "+", operator.mul: "x", torch.mul: "x",
           operator.sub: "-", operator.truediv: "/", operator.getitem: "index"}


class GraphNode(BaseModel):
    id: str
    op: str                           # input, module, function, method, parameter, output
    label: str
    type: str                         # module class, or the function or method name
    target: str                       # module or parameter path, "" otherwise
    shape: list[int] | None
    parameters: int                   # for modules and parameters
    shared: bool                      # a module or parameter used by more than one node
    scope: list[tuple[str, int, str]]  # enclosing block calls: path, call number, class


class GraphEdge(BaseModel):
    source: str
    target: str


class Module(BaseModel):
    type: str
    parameters: int
    calls: int


class ModelGraph(BaseModel):
    model: str                        # import path
    name: str                         # file stem: "looped.Gated"
    bases: list[str]                  # parent classes
    doc: str
    dimensions: dict
    vocab_size: int
    parameters: dict[str, int]
    modules: dict[str, Module]        # every block that encloses nodes
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class Tracer(fx.Tracer):
    """Records, for each node, the stack of non-leaf module calls it ran inside."""

    def __init__(self):
        super().__init__()
        self.stack, self.calls = [], {}

    def is_leaf_module(self, m, qualname):
        return isinstance(m, LEAVES) or super().is_leaf_module(m, qualname)

    def call_module(self, m, forward, args, kwargs):
        path = self.path_of_module(m)
        if self.is_leaf_module(m, path) or not path:
            return super().call_module(m, forward, args, kwargs)
        call = self.calls.get(path, 0)
        self.calls[path] = call + 1
        self.stack.append((path, call, type(m).__name__))
        try:
            return super().call_module(m, forward, args, kwargs)
        finally:
            self.stack.pop()

    def create_node(self, *args, **kwargs):
        node = super().create_node(*args, **kwargs)
        node.meta["scope"] = list(self.stack)
        return node


def name_of(fn) -> str:
    return SYMBOLS.get(fn, getattr(fn, "__name__", str(fn)))


def graph(path: str, cls, dims, vocab_size: int) -> ModelGraph:
    model = cls(dims, vocab_size).eval()
    tracer = Tracer()
    traced = fx.GraphModule(model, tracer.trace(model))
    fx_graph = traced.graph
    fx_graph.eliminate_dead_code()
    traced.recompile()
    ShapeProp(traced).propagate(torch.zeros(1, dims.context, dtype=torch.long))

    modules = dict(model.named_modules())
    params = dict(model.named_parameters())
    uses = {}
    for n in fx_graph.nodes:
        if n.op in ("call_module", "get_attr"):
            uses[n.target] = uses.get(n.target, 0) + 1

    keep = {n for n in fx_graph.nodes if "tensor_meta" in n.meta or n.op == "output"}
    nodes, edges = [], []
    for n in fx_graph.nodes:
        if n not in keep:
            continue
        meta = n.meta.get("tensor_meta")
        shape = list(meta.shape) if hasattr(meta, "shape") else None
        if n.op == "placeholder":
            op, label, kind, target, count = "input", "tokens", "input", "", 0
        elif n.op == "output":
            op, label, kind, target, count = "output", "logits", "output", "", 0
        elif n.op == "call_module":
            m = modules[n.target]
            op, label, kind, target = "module", n.target.rsplit(".", 1)[-1], type(m).__name__, n.target
            count = sum(p.numel() for p in m.parameters())
        elif n.op == "get_attr":
            op, label, kind, target = "parameter", n.target.rsplit(".", 1)[-1], "parameter", n.target
            count = params[n.target].numel() if n.target in params else 0
        elif n.op == "call_function":
            op, label, kind, target, count = "function", name_of(n.target), name_of(n.target), "", 0
        else:
            op, label, kind, target, count = "method", n.target, n.target, "", 0
        if op == "output":
            shape = nodes[-1].shape if nodes else None
        nodes.append(GraphNode(id=n.name, op=op, label=label, type=kind, target=target,
                               shape=shape, parameters=count,
                               shared=uses.get(target, 0) > 1 if target else False,
                               scope=n.meta.get("scope", [])))
        for source in n.all_input_nodes:
            if source in keep:
                edges.append(GraphEdge(source=source.name, target=n.name))

    blocks = {p: Module(type=type(modules[p]).__name__,
                        parameters=sum(q.numel() for q in modules[p].parameters()),
                        calls=c) for p, c in tracer.calls.items()}
    return ModelGraph(model=path, name=path.removeprefix("maribuild.models.").replace(":", "."),
                      bases=[b.__name__ for b in cls.__bases__],
                      doc=(cls.__doc__ or "").strip(), dimensions=dims.model_dump(),
                      vocab_size=vocab_size, parameters=model.parameter_counts(),
                      modules=blocks, nodes=nodes, edges=edges)


class Entry(BaseModel):
    name: str
    model: str
    bases: list[str]
    doc: str
    parameters: dict[str, int]
    passes: int                       # most calls of any block


def write(graphs: list[ModelGraph], out: Path) -> list[Path]:
    """Write each graph to OUT/graphs/NAME.json, refresh OUT/index.json from every
    graph there, and copy in the index and viewer pages."""
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    written = []
    for g in graphs:
        path = out / "graphs" / f"{g.name}.json"
        path.write_text(g.model_dump_json())
        written.append(path)
    entries = []
    for path in sorted((out / "graphs").glob("*.json")):
        g = ModelGraph.model_validate_json(path.read_text())
        entries.append(Entry(name=g.name, model=g.model, bases=g.bases, doc=g.doc,
                             parameters=g.parameters,
                             passes=max([m.calls for m in g.modules.values()] + [1])))
    (out / "index.json").write_text("[" + ",".join(e.model_dump_json() for e in entries) + "]")
    for page in PAGES:
        (out / page.name).write_text(page.read_text())
    return written
