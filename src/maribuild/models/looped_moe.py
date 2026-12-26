"""Looped MoE models whose passes differ in more than their input.

Both loop the whole stack (no prelude or coda). LOOM gives each pass its own
router over shared experts; Foil gives each pass its own attention over shared
experts and routers, with half the layers and twice the experts.
"""

import torch.nn as nn

from .gpt import Attention, Block
from .looped import Looped
from .moe import MoE, MoEBlock, MoELayer


class PerPassRouter(MoELayer):
    """One router (and noise projection) per pass; the experts are shared."""
    passes = 3

    def __init__(self, dims):
        super().__init__(dims)
        self.pass_index = 0
        self.routers = nn.ModuleList(nn.Linear(dims.d_model, self.experts, bias=False)
                                     for _ in range(self.passes))
        self.noises = nn.ModuleList(nn.Linear(dims.d_model, self.experts, bias=False)
                                    for _ in range(self.passes))
        del self.router, self.noise

    @property
    def router(self):
        return self.routers[self.pass_index]

    @property
    def noise(self):
        return self.noises[self.pass_index]


class LOOMBlock(MoEBlock):
    MLP = PerPassRouter


class LOOM(Looped, MoE):
    """LOOM (Looping Beyond Twice, 2026) as a sketch: the whole MoE stack runs
    `passes` times with a separate router per pass over shared experts; the
    input embedding is added back before each pass, and each pass's update to
    the state is scaled by 1/(p+1). Not included: the running average of
    attention outputs carried between passes, and training in segments of up
    to three passes with a loss each."""
    Block = LOOMBlock
    share = 0.0

    def step(self, p, start, x):
        x_in = x + start if p else x
        return x + (self.run(self.core(), x_in) - x) / (p + 1)


class PerPassAttention(Block):
    """A block with one attention layer per pass and one shared MLP."""
    MLP = MoELayer
    passes = 2

    def __init__(self, dims):
        super().__init__(dims)
        self.pass_index = 0
        self.attns = nn.ModuleList(Attention(dims) for _ in range(self.passes))
        del self.attn

    @property
    def attn(self):
        return self.attns[self.pass_index]


class WideLayer(MoELayer):
    experts = 16


class FoilBlock(PerPassAttention):
    MLP = WideLayer


class Foil(Looped, MoE):
    """How to Loop MoE (Foil, 2026): half the layers, each with twice the
    experts, run twice, which keeps expert parameters and expert calls per
    token equal to MoE's. Each pass has its own attention; experts and routers
    are shared between passes."""
    Block = FoilBlock
    share = 0.0
    passes = 2

    def __init__(self, dims, vocab_size):
        super().__init__(dims.model_copy(update={"n_layers": dims.n_layers // 2}), vocab_size)
        self.dims = dims
