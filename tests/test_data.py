import json

import numpy as np

from maribuild.data import DataEnvironment, DataSpecification
from maribuild.data.build import build
from tests.conftest import SPEC


def test_groups_stay_in_one_split(env_path):
    root = env_path.parent
    groups = {k: {json.loads(line)["group"]
                  for line in open(next(root.glob("sources/toy-*")) / f"{k}.jsonl")}
              for k in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


def test_byte_tokens_are_bytes_plus_one_eot_per_record(env_path):
    env = DataEnvironment.model_validate_json(env_path.read_text())
    for split in env.shards.values():
        for shards in split.values():
            shard = shards["bytes"]
            tokens = np.memmap(env_path.parent / shard.path, dtype=shard.dtype, mode="r")
            assert len(tokens) == shard.tokens == shard.bytes + shard.records
            assert (tokens == env.tokenisers["bytes"].specials["eot"]).sum() == shard.records


def test_rebuild_reuses_files_and_matches(env_path):
    before = env_path.read_text()
    again = build(DataSpecification.model_validate(SPEC), env_path.parent)
    assert again == env_path and again.read_text() == before


def test_report(env_path):
    from maribuild.data.report import environments, report, summary
    r = report(env_path)
    assert environments(env_path.parent, "toy") == [env_path]
    assert (env_path.parent / "reports" / env_path.name).exists()
    toy = r.sources["toy"]
    assert toy.groups["train"] + toy.groups["val"] + toy.groups["test"] == 3000 // 7 + 1
    assert toy.largest_group_share == 7 / toy.records["train"]
    t = toy.tokenisers["bytes"]
    assert 0 < t.vocab_used < 1 and t.bytes_per_token < 1
    assert 0 < t.unigram_bits_per_byte < 8
    assert t.top_tokens[0][0] == "' '"
    assert "toy" in summary(r)
