"""Experts shared between layers, without a full loop.

Each model here is an MoE whose expert banks are shared or pooled across
layers after construction. Attention, normalisation and (except where stated)
routers stay separate per layer. Parameters held by several layers are stored
once, so stored counts fall while compute stays that of MoE.
"""

import torch
import torch.nn as nn

from .moe import MoE, MoELayer


class ExpertTying(MoE):
    """Expert Tying (Tying the Loop, 2026): each group of `group` consecutive
    layers shares one bank of experts; routers, attention and normalisation
    stay separate per layer. Otherwise MoE."""
    group = 4

    def __init__(self, dims, vocab_size):
        super().__init__(dims, vocab_size)
        layers = self.moe_layers()
        for i, layer in enumerate(layers):
            layer.bank = layers[i - i % self.group].bank


class PooledLayer(MoELayer):
    """An MoE layer whose experts also read a learned vector for the layer
    calling them, so a pooled expert can tell which layer it is serving."""

    def __init__(self, dims):
        super().__init__(dims)
        self.depth = nn.Parameter(torch.zeros(dims.d_model))

    def expert_input(self, flat):
        return flat + self.depth


class MoRE(MoE):
    """Mixture of Reused Experts (2026): each pair of adjacent layers pools its
    experts, and each layer routes over the pooled 16 with its own router;
    a learned depth vector per layer is added to what the experts read.
    Choices per token rise from 28 to 120 pairs with no additional expert
    weights. Otherwise MoE."""

    def __init__(self, dims, vocab_size):
        super().__init__(dims, vocab_size)
        for block in self.blocks:
            block.mlp = PooledLayer(dims)
        layers = self.moe_layers()
        for a, b in zip(layers[0::2], layers[1::2]):
            pool = nn.ModuleList([*a.bank, *b.bank])
            for layer in (a, b):
                layer.bank = pool
                layer.experts = len(pool)
                layer.router = nn.Linear(dims.d_model, len(pool), bias=False)
                layer.noise = nn.Linear(dims.d_model, len(pool), bias=False)
                layer.counts = torch.zeros(len(pool))
        self.apply(self.init_weights)


class UniPoolLayer(MoELayer):
    """Routes over the model's global pool, restricted by `allowed` (one row of
    the model's ownership mask) once ownership is assigned."""

    def __init__(self, dims, pool, row):
        nn.Module.__init__(self)
        self.experts = len(pool)
        self.router = nn.Linear(dims.d_model, self.experts, bias=False)
        self.noise = nn.Linear(dims.d_model, self.experts, bias=False)
        self.bank = pool
        self.row = row
        self.penalty = 0.0             # added to scores of experts this layer does not own
        self.register_buffer("owned", torch.ones(self.experts, dtype=torch.bool))
        self.register_buffer("usage", torch.zeros(self.experts))
        self.aux = torch.zeros(())
        self.counts = torch.zeros(self.experts)

    def scores(self, flat):
        logits = super().scores(flat)
        return logits + (~self.owned) * self.penalty

    def forward(self, x):
        out = super().forward(x)
        if self.training:
            self.usage += self.counts
        return out


class UniPool(MoE):
    """UniPool (2026) as a sketch: every layer routes over one global pool of
    all the experts (8 per layer) for the first `open_until` of training; at
    that point each expert is assigned to the layer that used it most, 8 per
    layer; over the next stretch, to `locked_from`, scores of experts a layer
    does not own are pushed down until they are excluded, and from then on the
    model is a conventional MoE. The original adds a loss that steers each
    layer towards its share during the transition; this uses only the score
    penalty and MoE's balancing loss."""
    open_until = 0.1
    locked_from = 0.2

    def __init__(self, dims, vocab_size):
        super().__init__(dims, vocab_size)
        pool = nn.ModuleList(e for m in self.moe_layers() for e in m.bank)
        for i, block in enumerate(self.blocks):
            block.mlp = UniPoolLayer(dims, pool, i)
        self.register_buffer("assigned", torch.tensor(False))
        self.apply(self.init_weights)

    def assign(self):
        """Give each expert to the layer that used it most, 8 per layer."""
        layers = self.moe_layers()
        usage = torch.stack([m.usage for m in layers])          # (layers, experts)
        share = usage.shape[1] // usage.shape[0]
        owner = torch.full((usage.shape[1],), -1)
        taken = [0] * len(layers)
        for flat in usage.flatten().argsort(descending=True).tolist():
            layer, expert = divmod(flat, usage.shape[1])
            if owner[expert] < 0 and taken[layer] < share:
                owner[expert], taken[layer] = layer, taken[layer] + 1
        for i, m in enumerate(layers):
            m.owned.copy_(owner.to(m.owned.device) == i)
        self.assigned.fill_(True)

    def schedule(self, progress):
        if progress >= self.open_until and not bool(self.assigned):
            self.assign()
        if bool(self.assigned):
            t = min(1.0, (progress - self.open_until) / (self.locked_from - self.open_until))
            for m in self.moe_layers():
                m.penalty = -1e4 if t >= 1 else -10.0 * t
