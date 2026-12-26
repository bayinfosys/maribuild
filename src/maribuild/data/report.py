"""Reports on DataEnvironments.

For each source: records, bytes and length quantiles per split, the number of
groups and the share of the largest. For each tokeniser: tokens per split,
bytes per token, the share of the vocabulary used, the unigram entropy in bits
per byte (the score of a model that ignores context, so any trained model
should beat it), and the most frequent tokens.

Reports go to ROOT/reports/<environment file stem>.json.
"""

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from tqdm import tqdm

from .schema import DataEnvironment
from .tokenisers import TOKENISERS

log = logging.getLogger(__name__)


class TokeniserReport(BaseModel):
    tokens: dict[str, int]            # per split
    bytes_per_token: float            # training split
    vocab_used: float                 # share of the vocabulary seen in training
    unigram_bits_per_byte: float      # entropy of training token frequencies
    top_tokens: list[tuple[str, float]]   # 20 most frequent, with their share


class SourceReport(BaseModel):
    revision: str
    licence: str
    weight: float
    records: dict[str, int]
    bytes: dict[str, int]
    length_quantiles: list[int]       # bytes per record at 0, 10, 50, 90, 100%
    groups: dict[str, int]            # per split
    largest_group_share: float        # of training records
    tokenisers: dict[str, TokeniserReport]


class DataReport(BaseModel):
    environment: str                  # file name
    id: str
    name: str
    sources: dict[str, SourceReport]


def token_counts(path: Path, dtype: str, vocab: int) -> np.ndarray:
    tokens = np.memmap(path, dtype=dtype, mode="r")
    counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(tokens), 1 << 26):
        counts += np.bincount(tokens[i:i + (1 << 26)].astype(np.int64), minlength=vocab)
    return counts


def tokeniser_report(env, root, source, name, tokeniser) -> TokeniserReport:
    info = env.tokenisers[name]
    shards = {k: env.shards[k][source][name] for k in env.shards}
    train = shards["train"]
    counts = token_counts(root / train.path, train.dtype, info.vocab_size)
    p = counts[counts > 0] / counts.sum()
    bytes_per_token = train.bytes / train.tokens
    top = np.argsort(counts)[::-1][:20]
    return TokeniserReport(
        tokens={k: s.tokens for k, s in shards.items()},
        bytes_per_token=bytes_per_token,
        vocab_used=float((counts > 0).mean()),
        unigram_bits_per_byte=float(-(p * np.log2(p)).sum() / bytes_per_token),
        top_tokens=[(ascii(tokeniser.decode([int(i)])), float(counts[i] / counts.sum()))
                    for i in top])


def report(path: Path) -> DataReport:
    env = DataEnvironment.model_validate_json(path.read_text())
    root = path.parent
    tokenisers = {t.name: TOKENISERS[t.name](**t.options) for t in env.specification.tokenisers}
    sources = {}
    for spec in env.specification.sources:
        name, stats = spec.name, env.sources[spec.name]
        split_dir = root / Path(env.shards["train"][name][next(iter(tokenisers))].path).parent.parent
        groups = {}
        for k in env.shards:
            with (split_dir / f"{k}.jsonl").open() as f:
                groups[k] = Counter(json.loads(line)["group"]
                                    for line in tqdm(f, desc=f"report {name}: {k} groups",
                                                     unit=" records", leave=False))
        sources[name] = SourceReport(
            revision=stats.revision, licence=stats.licence, weight=spec.weight,
            records=stats.records, bytes=stats.bytes, length_quantiles=stats.length_quantiles,
            groups={k: len(g) for k, g in groups.items()},
            largest_group_share=max(groups["train"].values()) / stats.records["train"],
            tokenisers={t: tokeniser_report(env, root, name, t, tok)
                        for t, tok in tokenisers.items()})
    result = DataReport(environment=path.name, id=env.id,
                        name=env.specification.name, sources=sources)
    out = root / "reports" / path.name
    out.parent.mkdir(exist_ok=True)
    out.write_text(result.model_dump_json(indent=2))
    log.info("wrote %s", out)
    return result


def environments(root: Path, name: str | None) -> list[Path]:
    """Environment files under ROOT, optionally those whose name or stem matches."""
    paths = sorted(p for p in root.glob("*.json"))
    if name:
        paths = [p for p in paths if p.stem == name or p.stem.rsplit("-", 1)[0] == name]
    return paths


def summary(r: DataReport) -> str:
    lines = [f"{r.environment}  ({r.name}, {r.id[:12]})"]
    for name, s in r.sources.items():
        lines.append(f"  {name}  weight {s.weight}  {s.licence}")
        lines.append(f"    records {s.records}  MB {({k: round(v / 1e6) for k, v in s.bytes.items()})}")
        lines.append(f"    record bytes at 0/10/50/90/100%: {s.length_quantiles}")
        lines.append(f"    groups {s.groups}  largest group {s.largest_group_share:.1%} of train")
        for t, tr in s.tokenisers.items():
            lines.append(f"    {t}: {tr.tokens['train'] / 1e6:.1f}M train tokens, "
                         f"{tr.bytes_per_token:.2f} bytes/token, vocab used {tr.vocab_used:.1%}, "
                         f"unigram {tr.unigram_bits_per_byte:.3f} bits/byte")
            lines.append("      top: " + " ".join(f"{tok}" for tok, _ in tr.top_tokens[:10]))
    return "\n".join(lines)


def run(root: Path, name: str | None) -> list[DataReport]:
    paths = environments(root, name)
    if not paths:
        raise SystemExit(f"no DataEnvironment under {root}" + (f" named {name}" if name else ""))
    reports = []
    for path in paths:
        log.info("report %s", path.name)
        reports.append(report(path))
        print(summary(reports[-1]))
    return reports


