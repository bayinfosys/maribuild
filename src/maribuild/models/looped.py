"""Looped models: the same layers run more than once per token.

Looped splits the blocks into a prelude that runs once, a core that runs
`passes` times and a coda that runs once. Its subclasses change what each
pass starts from and which passes receive gradients. Before each pass, every
module with a `pass_index` attribute is told the pass number, so a module can
hold one copy of something per pass (a router, an attention layer).
"""

import torch
import torch.nn as nn

from .gpt import GPT
from .moe import MoE


class UniversalTransformer(GPT):
    """Universal Transformer (Dehghani et al., 2018), without halting: one
    block run n_layers times, with a learned embedding for each pass added
    before it. Stores one block's weights and does n_layers blocks of work."""

    def __init__(self, dims, vocab_size):
        super().__init__(dims.model_copy(update={"n_layers": 1}), vocab_size)
        self.dims = dims
        self.steps = nn.Parameter(torch.zeros(dims.n_layers, dims.d_model))

    def layers(self, x):
        for i in range(self.dims.n_layers):
            x = self.blocks[0](x + self.steps[i])
        return x


class Looped(GPT):
    """Prelude, core run `passes` times, coda: a quarter of the layers each
    side of the core, so 3, 6 and 3 of 12. Each pass feeds the last one's
    output straight back in."""
    share = 0.25                      # of the layers in the prelude, and in the coda
    passes = 3

    def __init__(self, dims, vocab_size):
        super().__init__(dims, vocab_size)
        self.prelude = self.coda = int(dims.n_layers * self.share)

    def core(self):
        return self.blocks[self.prelude:len(self.blocks) - self.coda]

    def run(self, blocks, x):
        for block in blocks:
            x = block(x)
        return x

    def step(self, p, start, x):
        """One pass of the core. p counts from 0; start is the prelude's output."""
        return self.run(self.core(), x)

    def layers(self, x):
        x = start = self.run(self.blocks[:self.prelude], x)
        self.deltas = []
        for p in range(self.passes):
            for m in self.modules():
                if hasattr(m, "pass_index"):
                    m.pass_index = p
            before, x = x, self.step(p, start, x)
            self.deltas.append(((x - before).norm() / before.norm()).detach())
        return self.run(self.blocks[len(self.blocks) - self.coda:], x)

    def stats(self) -> dict:
        """Relative change in the state over each pass."""
        return {**super().stats(),
                **{f"pass_change/{p}": float(d) for p, d in enumerate(getattr(self, "deltas", []))}}


class Gated(Looped):
    """Every pass starts from the prelude's output and adds the previous
    pass's result through a learned gate, one per pass and channel. The gate
    starts closed, so at initialisation every pass computes the same thing
    and the model equals its unlooped equivalent."""

    def __init__(self, dims, vocab_size):
        super().__init__(dims, vocab_size)
        self.gate = nn.Parameter(torch.zeros(self.passes, dims.d_model))

    def step(self, p, start, x):
        return self.run(self.core(), start + self.gate[p] * (x if p else torch.zeros_like(x)))

    def stats(self) -> dict:
        return {**super().stats(), "gate_mean": float(self.gate.detach().abs().mean())}


class Inkling2Mini(Gated, MoE):
    """Inkling 2 Mini (Thinking Machines, 2026), at reduced size: a gated loop
    over the middle half of an MoE stack, three passes. The original has 128
    experts and chooses 8; this keeps MoE's 8 and 2."""


class Dory(Looped):
    """Dory1.0 (NVIDIA, 2026) as a sketch: the prelude's output is added back
    before every pass, only the final pass receives gradients, and the state
    is rescaled to unit RMS after each pass (in place of the full
    normalised-GPT parameterisation). The added prelude output is what lets
    gradients reach the prelude and the embeddings past the passes run
    without them."""

    def step(self, p, start, x):
        if p < self.passes - 1:
            with torch.no_grad():
                x = self.run(self.core(), x + start)
        else:
            x = self.run(self.core(), x.detach() + start)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
