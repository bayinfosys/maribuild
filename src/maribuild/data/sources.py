"""Data sources.

Each source is a registered subclass. Its records() yields dicts with an id, a
group (records in one group always share a split) and the record body. For a
given revision, a source yields the same records in the same order, so a
max_bytes cap selects the same records on every rebuild.
"""

import gzip
import json
import logging
from fnmatch import fnmatch
from urllib.parse import urlparse

SOURCES = {}
log = logging.getLogger(__name__)


def register(cls):
    SOURCES[cls.name] = cls
    return cls


class Source:
    """Base class. body is "documents" (a text field) or "conversations"."""
    name: str
    licence: str
    body = "documents"

    def resolve(self, revision: str | None) -> str:
        return revision or "local"

    def records(self, revision: str):
        raise NotImplementedError


class HubSource(Source):
    """A dataset on the Hugging Face Hub, streamed in file order."""
    repo: str
    config: str | None = None

    def resolve(self, revision):
        from huggingface_hub import HfApi
        return revision or HfApi().dataset_info(self.repo).sha

    def stream(self, revision):
        from datasets import load_dataset
        return load_dataset(self.repo, self.config, split="train",
                            streaming=True, revision=revision)

    def records(self, revision):
        for row in self.stream(revision):
            yield self.record(row)

    def record(self, row) -> dict:
        raise NotImplementedError


class HubFiles(HubSource):
    """Gzipped JSON Lines files in a Hugging Face dataset repository. Each file
    is downloaded whole into the Hub cache (.cache/data/hub when run through
    maribuild data), then read line by line in sorted file order."""
    pattern: str                      # glob within the repository

    def stream(self, revision):
        from huggingface_hub import HfApi, hf_hub_download
        files = HfApi().list_repo_files(self.repo, repo_type="dataset", revision=revision)
        names = sorted(f for f in files if fnmatch(f, self.pattern))
        for i, name in enumerate(names, 1):
            log.info("%s: %s (%d of %d)", self.name, name, i, len(names))
            path = hf_hub_download(self.repo, name, repo_type="dataset", revision=revision)
            with gzip.open(path, "rt", encoding="utf-8") as lines:
                for line in lines:
                    yield json.loads(line)


@register
class FineWebEdu(HubSource):
    """Common Crawl filtered by an educational-value classifier (Penedo et al.,
    2024). The 10B-token sample. Grouped by site."""
    name = "fineweb_edu"
    licence = "ODC-By 1.0"
    repo = "HuggingFaceFW/fineweb-edu"
    config = "sample-10BT"

    def record(self, row):
        return {"id": row["id"], "group": urlparse(row["url"]).netloc,
                "text": row["text"]}


@register
class WikipediaEn(HubSource):
    """English Wikipedia, 1 November 2023 dump. One group per article."""
    name = "wikipedia_en"
    licence = "CC BY-SA 4.0"
    repo = "wikimedia/wikipedia"
    config = "20231101.en"

    def record(self, row):
        return {"id": row["id"], "group": row["id"],
                "text": row["title"] + "\n\n" + row["text"]}


@register
class CommonPileStackV2(HubFiles):
    """Source files in every language from Common Pile v0.1's openly licensed
    Stack v2 subset (Kandpal et al., 2025), in file order. Grouped by repository."""
    name = "common_pile_stackv2"
    licence = "Openly licensed, per file (metadata.license)"
    repo = "common-pile/stackv2"
    pattern = "documents/*.jsonl.gz"

    def record(self, row):
        meta = row["metadata"]
        repo = "/".join(urlparse(meta.get("url") or "").path.split("/")[1:3])
        return {"id": row["id"], "group": repo or meta["directory_id"], "text": row["text"]}
