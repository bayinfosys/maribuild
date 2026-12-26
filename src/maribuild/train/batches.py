"""Batches drawn from one split of a DataEnvironment.

Each sequence picks its source by weight, then a window at a uniformly random
position in that source's token file. The generator state is a plain dict, so
it saves with a checkpoint and a resumed run draws the same windows.
"""

from pathlib import Path

import numpy as np
import torch

from maribuild.data.schema import DataEnvironment
from maribuild.models.gpt import Batch


class Batches:
    def __init__(self, env: DataEnvironment, root: Path, tokeniser: str, split: str,
                 context: int, seed: int):
        shards = {name: s[tokeniser] for name, s in env.shards[split].items()}
        weights = {s.name: s.weight for s in env.specification.sources}
        self.names = sorted(shards)
        w = np.array([weights[n] for n in self.names])
        self.p = w / w.sum()
        self.tokens = {n: np.memmap(root / shards[n].path, dtype=shards[n].dtype, mode="r")
                       for n in self.names}
        self.masks = {n: np.memmap(root / shards[n].mask, dtype=np.uint8, mode="r")
                      if shards[n].mask else None for n in self.names}
        self.bytes_per_token = {n: shards[n].bytes / shards[n].tokens for n in self.names}
        self.context = context
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def sample(self, n: int, device, source: str | None = None) -> Batch:
        T = self.context
        names = [source] * n if source else self.rng.choice(self.names, size=n, p=self.p)
        xs, ys, ms = [], [], []
        for name in names:
            i = int(self.rng.integers(0, len(self.tokens[name]) - T - 1))
            xs.append(self.tokens[name][i:i + T])
            ys.append(self.tokens[name][i + 1:i + T + 1])
            mask = self.masks[name]
            ms.append(np.ones(T, np.uint8) if mask is None else mask[i + 1:i + T + 1])
        x, y, m = (torch.from_numpy(np.stack(a).astype(np.int64)).to(device) for a in (xs, ys, ms))
        return Batch(x, y, m.float())
