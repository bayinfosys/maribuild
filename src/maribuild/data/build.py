"""Build a DataEnvironment from a DataSpecification.

Steps: resolve revisions, fetch, split, tokenise. Layout under ROOT:

    raw/<source>-<revision>-<cap>.jsonl          fetched records
    sources/<source>-<key>/{train,val,test}.jsonl split records, and stats.json
    sources/<source>-<key>/tokens/<split>.<tokeniser>.bin, with a .json record
    <name>-<id>.json                              the DataEnvironment

Many environments share one ROOT. A source's key hashes its revision, cap and
the split settings, so environments that share a source share its files. Each
output is written to a temporary file and renamed, so an existing file is
complete and a rerun skips it.
"""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from .schema import (DataEnvironment, DataSpecification, Shard, SourceStats,
                     SplitSpecification, TokeniserInfo)
from .sources import SOURCES
from .tokenisers import TOKENISERS

SPLITS = ("train", "val", "test")
log = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def fetch(source, revision: str, max_bytes: int | None, raw: Path) -> Path:
    """Write the source's records as JSON Lines, up to max_bytes of text."""
    path = raw / f"{source.name}-{revision[:12]}-{max_bytes or 'all'}.jsonl"
    if path.exists():
        log.info("fetch %s: done (%s)", source.name, path.name)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp, total = path.with_suffix(".tmp"), 0
    with tmp.open("w") as f, tqdm(total=max_bytes, unit="B", unit_scale=True,
                                  desc=f"fetch {source.name}") as bar:
        for record in source.records(revision):
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
            n = len(record["text"].encode("utf-8"))
            total += n
            bar.update(n)
            if max_bytes and total >= max_bytes:
                break
    tmp.rename(path)
    return path


def split(source, revision: str, raw: Path, spec: SplitSpecification, out: Path) -> SourceStats:
    """Assign whole groups to train, val and test with GroupShuffleSplit."""
    stats_path = out / "stats.json"
    if stats_path.exists():
        log.info("split %s: done (%s)", source.name, out.name)
        return SourceStats.model_validate_json(stats_path.read_text())
    with raw.open() as f:
        records = [json.loads(line) for line in tqdm(f, desc=f"split {source.name}: read",
                                                     unit=" records")]
    groups = np.array([r["group"] for r in records])
    index = np.arange(len(records))

    rest, test = next(GroupShuffleSplit(1, test_size=spec.test, random_state=spec.seed)
                      .split(index, groups=groups))
    train, val = next(GroupShuffleSplit(1, test_size=spec.val / (1 - spec.test),
                                        random_state=spec.seed)
                      .split(rest, groups=groups[rest]))
    assignment = {"train": rest[train], "val": rest[val], "test": test}

    lengths = np.array([len(r["text"].encode("utf-8")) for r in records])
    for name, rows in assignment.items():
        path = out / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for i in tqdm(np.sort(rows), desc=f"split {source.name}: {name}", unit=" records"):
                f.write(json.dumps(records[i], ensure_ascii=True) + "\n")
        tmp.rename(path)

    stats = SourceStats(
        revision=revision, licence=source.licence, body=source.body,
        records={k: len(v) for k, v in assignment.items()},
        bytes={k: int(lengths[v].sum()) for k, v in assignment.items()},
        length_quantiles=[int(q) for q in np.quantile(lengths, [0, 0.1, 0.5, 0.9, 1])],
    )
    stats_path.write_text(stats.model_dump_json(indent=2))
    log.info("split %s: %s records", source.name, stats.records)
    return stats


def tokenise(records: Path, tokeniser, out: Path, rel: str) -> Shard:
    """Encode each record, append eot, and write one flat token array."""
    path, meta = out / rel, out / (rel + ".json")
    if meta.exists():
        log.info("tokenise %s: done", rel)
        return Shard.model_validate_json(meta.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    eot, n_records, n_bytes, n_tokens = tokeniser.specials["eot"], 0, 0, 0
    tmp = path.with_suffix(".tmp")
    with records.open() as src, tmp.open("wb") as dst, \
            tqdm(total=records.stat().st_size, unit="B", unit_scale=True,
                 desc=f"tokenise {rel}") as bar:
        while lines := [line for _, line in zip(range(1024), src)]:
            texts = [json.loads(line)["text"] for line in lines]
            ids = np.concatenate([np.array(t + [eot], dtype=tokeniser.dtype)
                                  for t in tokeniser.encode_batch(texts)])
            ids.tofile(dst)
            n_records += len(texts)
            n_bytes += sum(len(t.encode("utf-8")) for t in texts)
            n_tokens += len(ids)
            bar.update(sum(len(line) for line in lines))
    tmp.rename(path)
    log.info("tokenise %s: hashing", rel)
    shard = Shard(path=rel, dtype=tokeniser.dtype, records=n_records,
                  bytes=n_bytes, tokens=n_tokens, sha256=sha256(path))
    meta.write_text(shard.model_dump_json(indent=2))
    return shard


def build(spec: DataSpecification, root: Path) -> Path:
    """Run every step and write ROOT/<name>-<id>.json. Returns its path."""
    pinned = spec.model_copy(deep=True)
    for s in pinned.sources:
        s.revision = SOURCES[s.name]().resolve(s.revision)
        log.info("resolve %s: %s", s.name, s.revision)
    env_id = hashlib.sha256(pinned.model_dump_json().encode()).hexdigest()
    tokenisers = {t.name: TOKENISERS[t.name](**t.options) for t in pinned.tokenisers}

    sources, shards = {}, {k: {} for k in SPLITS}
    for s in pinned.sources:
        source = SOURCES[s.name]()
        key = hashlib.sha256(json.dumps(
            [s.revision, s.max_bytes, pinned.split.model_dump()]).encode()).hexdigest()
        rel = f"sources/{s.name}-{key[:12]}"
        raw = fetch(source, s.revision, s.max_bytes, root / "raw")
        sources[s.name] = split(source, s.revision, raw, pinned.split, root / rel)
        for k in SPLITS:
            shards[k][s.name] = {
                name: tokenise(root / rel / f"{k}.jsonl", tok, root,
                               f"{rel}/tokens/{k}.{name}.bin")
                for name, tok in tokenisers.items()}

    env = DataEnvironment(
        id=env_id, specification=pinned, sources=sources, shards=shards,
        tokenisers={name: TokeniserInfo(vocab_size=t.vocab_size, specials=t.specials,
                                        dtype=t.dtype)
                    for name, t in tokenisers.items()})
    path = root / f"{pinned.name}-{env_id[:12]}.json"
    path.write_text(env.model_dump_json(indent=2))
    log.info("wrote %s", path)
    return path
