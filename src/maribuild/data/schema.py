"""JSON records for the data build.

A DataSpecification is written by hand and names what to build. The build
writes a DataEnvironment, which is the only data description training reads.
Every model here round-trips through model_dump_json and model_validate_json.
"""

from pydantic import BaseModel, Field


class SourceSpecification(BaseModel):
    name: str                         # a registered Source subclass
    weight: float                     # sampling weight during training
    max_bytes: int | None = None      # cap on fetched text, taken in stream order
    revision: str | None = None       # None resolves to the latest at build time


class SplitSpecification(BaseModel):
    val: float = 0.005                # fractions of groups, not of records
    test: float = 0.005
    seed: int = 0


class TokeniserSpecification(BaseModel):
    name: str                         # a registered Tokeniser subclass
    options: dict = Field(default_factory=dict)


class DataSpecification(BaseModel):
    """Input to the build: sources, weights, split and tokenisers."""
    name: str                         # readable prefix of the DataEnvironment file name
    sources: list[SourceSpecification]
    split: SplitSpecification = SplitSpecification()
    tokenisers: list[TokeniserSpecification]


class TokeniserInfo(BaseModel):
    vocab_size: int
    specials: dict[str, int]          # eot, pad and the chat role tokens
    dtype: str                        # dtype of its token files


class Shard(BaseModel):
    path: str                         # relative to ROOT, where the DataEnvironment file sits
    mask: str | None = None           # conversations only
    dtype: str
    records: int
    bytes: int
    tokens: int
    sha256: str


class SourceStats(BaseModel):
    revision: str
    licence: str
    body: str                         # "documents" or "conversations"
    records: dict[str, int]           # per split
    bytes: dict[str, int]             # per split
    length_quantiles: list[int]       # bytes per record at 0, 10, 50, 90, 100%


class DataEnvironment(BaseModel):
    """Output of the build. The only data description training reads."""
    schema_version: int = 1
    id: str                           # hash of the specification with revisions resolved
    specification: DataSpecification  # revisions resolved, so it rebuilds exactly
    sources: dict[str, SourceStats]
    tokenisers: dict[str, TokeniserInfo]
    shards: dict[str, dict[str, dict[str, Shard]]]   # split, source, tokeniser
