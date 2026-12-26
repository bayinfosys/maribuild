"""Baseline decoder and the 2017 post-norm variant.

GPT is GPT-2 (Radford et al., 2019) at reduced size: learned positions,
pre-norm blocks of causal attention and a GELU MLP, and a head tied to the
token embedding. At this scale it also stands in for GPT-1, GPT-3 (without its
sparse attention layers) and nanoGPT.

Every model in the package inherits from GPT. A subclass changes the block by
setting its Block class attribute (and a block changes its parts through its
Attention and MLP attributes), changes the order blocks run in by overriding
layers, and changes training behaviour by overriding loss, trainable,
schedule, stats or load_base.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Batch:
    x: torch.Tensor                   # (B, T) input tokens
    y: torch.Tensor                   # (B, T) next tokens
    mask: torch.Tensor                # (B, T) 1 where the position carries loss


class Attention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, dims):
        super().__init__()
        self.heads = dims.n_heads
        self.qkv = nn.Linear(dims.d_model, 3 * dims.d_model)
        self.out = nn.Linear(dims.d_model, dims.d_model)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (self.qkv(x).view(B, T, 3, self.heads, C // self.heads)
                   .transpose(1, 3).unbind(2))                       # each (B, H, T, D)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    """Two layers, `hidden` times wider in the middle."""
    hidden = 4

    def __init__(self, dims):
        super().__init__()
        self.up = nn.Linear(dims.d_model, self.hidden * dims.d_model)
        self.down = nn.Linear(self.hidden * dims.d_model, dims.d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """Pre-norm: x + attn(norm(x)), then x + mlp(norm(x))."""
    Attention = Attention
    MLP = MLP

    def __init__(self, dims):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dims.d_model), self.Attention(dims)
        self.norm2, self.mlp = nn.LayerNorm(dims.d_model), self.MLP(dims)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    """GPT-2 (Radford et al., 2019) at reduced size: pre-norm blocks of causal
    attention and a GELU MLP, learned positions, and a head tied to the token
    embedding. The base class of every model here."""
    Block = Block

    def __init__(self, dims, vocab_size: int):
        super().__init__()
        self.dims = dims
        self.tokens = nn.Embedding(vocab_size, dims.d_model)
        self.positions = nn.Embedding(dims.context, dims.d_model)
        self.blocks = nn.ModuleList(self.Block(dims) for _ in range(dims.n_layers))
        self.norm = nn.LayerNorm(dims.d_model)
        self.head = nn.Linear(dims.d_model, vocab_size, bias=False)
        self.head.weight = self.tokens.weight
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def embed(self, idx):
        return self.tokens(idx) + self.positions(torch.arange(idx.shape[1], device=idx.device))

    def layers(self, x):
        """The blocks between the embedding and the head."""
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, idx):
        return self.head(self.norm(self.layers(self.embed(idx))))

    def nll(self, batch: Batch):
        """Masked next-token cross-entropy, in nats per token."""
        logits = self(batch.x)
        nll = F.cross_entropy(logits.flatten(0, 1).float(), batch.y.flatten(), reduction="none")
        mask = batch.mask.flatten()
        return (nll * mask).sum() / mask.sum()

    def loss(self, batch: Batch):
        """The training objective. Subclasses add auxiliary terms here."""
        return self.nll(batch)

    def trainable(self):
        return list(self.parameters())

    def schedule(self, progress: float):
        """Called before every step with progress in [0, 1)."""

    def stats(self) -> dict:
        return {}

    def load_base(self, state: dict):
        """Load a base run's weights by name; new parameters keep their initialisation."""
        return self.load_state_dict(state, strict=False)

    def active_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def compute_parameters(self) -> int:
        """Non-embedding parameters a token passes through, counted once per use.

        One forward pass with hooks on every module adds each module's own
        parameters once per call. An MoE layer counts its router and top_k
        experts per call in place of its whole bank. For a dense model this
        equals the non-embedding count; a looped core counts once per pass.
        """
        from .moe import MoELayer
        embedding = {id(self.tokens.weight), id(self.positions.weight)}
        experts = {id(p) for m in self.modules() if isinstance(m, MoELayer)
                   for p in m.bank.parameters()}
        total, hooks = [0], []

        def count(module, args, output):
            own = [p for p in module.parameters(recurse=False)
                   if id(p) not in embedding and id(p) not in experts]
            total[0] += sum(p.numel() for p in own)
            if isinstance(module, MoELayer):
                total[0] += module.top_k * sum(p.numel() for p in module.bank[0].parameters())

        for m in self.modules():
            hooks.append(m.register_forward_hook(count))
        training = self.training
        self.eval()
        with torch.no_grad():
            self(torch.zeros(1, 2, dtype=torch.long, device=self.tokens.weight.device))
        self.train(training)
        for h in hooks:
            h.remove()
        return total[0]

    def parameter_counts(self) -> dict[str, int]:
        stored = sum(p.numel() for p in self.parameters())
        embedding = self.tokens.weight.numel() + self.positions.weight.numel()
        return {"stored": stored, "active": self.active_parameters(),
                "non_embedding": stored - embedding, "compute": self.compute_parameters(),
                "trainable": sum(p.numel() for p in self.trainable() if p.requires_grad)}


class PostNormBlock(Block):
    """Post-norm: norm(x + attn(x)), then norm(x + mlp(x))."""

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.mlp(x))


class Transformer2017(GPT):
    """The decoder block of Vaswani et al. (2017), also used by GPT-1: layer
    normalisation after each residual addition. Otherwise GPT."""
    Block = PostNormBlock
