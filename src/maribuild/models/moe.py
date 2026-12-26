"""Sparsely gated mixture of experts (Shazeer et al., 2017).

Each block's MLP becomes a layer of `experts` smaller MLPs and a router that
sends each token to the `top_k` with the highest scores, adding learned noise
to the scores during training. The selected experts' outputs are summed with
softmax weights over the chosen scores. Otherwise GPT.

Experts are half the width of the dense MLP, so a token's two experts do the
dense MLP's work and the layer stores four times its weights. Load balancing
uses the auxiliary loss of the Switch Transformer (Fedus et al., 2021), the
number of experts times the sum over experts of (share of routed tokens) x
(mean router probability), in place of Shazeer's smoothed load estimate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import GPT, MLP, Block


class Expert(MLP):
    hidden = 2


class MoELayer(nn.Module):
    experts = 8
    top_k = 2

    def __init__(self, dims):
        super().__init__()
        self.router = nn.Linear(dims.d_model, self.experts, bias=False)
        self.noise = nn.Linear(dims.d_model, self.experts, bias=False)
        self.bank = nn.ModuleList(Expert(dims) for _ in range(self.experts))
        self.aux = torch.zeros(())
        self.counts = torch.zeros(self.experts)

    def expert_input(self, flat):
        """What the experts read; the router always reads the token itself."""
        return flat

    def scores(self, flat):
        logits = self.router(flat)
        if self.training:
            logits = logits + torch.randn_like(logits) * F.softplus(self.noise(flat))
        return logits

    def forward(self, x):
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        logits = self.scores(flat)
        scores, chosen = logits.topk(self.top_k, dim=-1)
        gates = scores.softmax(dim=-1)
        out, inputs = torch.zeros_like(flat), self.expert_input(flat)
        for e, expert in enumerate(self.bank):
            rows, slot = (chosen == e).nonzero(as_tuple=True)
            if len(rows):
                y = expert(inputs[rows]) * gates[rows, slot, None]
                out = out.index_add(0, rows, y.to(out.dtype))
        counts = F.one_hot(chosen, self.experts).sum((0, 1)).float()
        share = counts / counts.sum()
        self.aux = self.experts * (share * logits.softmax(-1).mean(0)).sum()
        self.counts = counts.detach()
        return out.view(B, T, C)


class MoEBlock(Block):
    MLP = MoELayer


class MoE(GPT):
    """Sparsely gated mixture of experts (Shazeer et al., 2017): each MLP
    becomes 8 half-width experts, 2 chosen per token by a noisy router."""
    Block = MoEBlock
    aux_weight = 0.01

    def moe_layers(self):
        return [m for m in self.modules() if isinstance(m, MoELayer)]

    def loss(self, batch):
        return self.nll(batch) + self.aux_weight * sum(m.aux for m in self.moe_layers())

    def active_parameters(self) -> int:
        """Stored parameters, with each layer's bank counted as its top_k experts.
        Banks shared between layers are counted once, up to their full size."""
        banks = {id(m.bank): m.bank for m in self.moe_layers()}
        bank = sum(p.numel() for b in banks.values() for p in b.parameters())
        used = sum(m.top_k * sum(p.numel() for p in m.bank[0].parameters())
                   for m in self.moe_layers())
        return super().active_parameters() - bank + min(bank, used)

    def stats(self) -> dict:
        """Expert-use entropy (1 is uniform) and the busiest expert's share, averaged over layers."""
        entropy, busiest = [], []
        for m in self.moe_layers():
            p = m.counts / m.counts.sum().clamp(min=1)
            entropy.append(float(-(p * p.clamp(min=1e-9).log()).sum() / torch.log(torch.tensor(m.experts))))
            busiest.append(float(p.max()))
        return {"expert_entropy": sum(entropy) / len(entropy),
                "expert_busiest": sum(busiest) / len(busiest)}
