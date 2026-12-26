"""Tokenisers.

Every tokeniser appends the same special tokens after its base vocabulary, so
base and instruct runs share one vocabulary.
"""

SPECIALS = ["eot", "pad", "system", "user", "assistant", "end_turn"]
TOKENISERS = {}


def register(cls):
    TOKENISERS[cls.name] = cls
    return cls


class Tokeniser:
    """Base class. Subclasses set name and base_size and implement encode and decode."""
    name: str
    base_size: int

    @property
    def specials(self) -> dict[str, int]:
        return {s: self.base_size + i for i, s in enumerate(SPECIALS)}

    @property
    def vocab_size(self) -> int:
        return self.base_size + len(SPECIALS)

    @property
    def dtype(self) -> str:
        return "uint16" if self.vocab_size <= 2**16 else "uint32"

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]


class Tiktoken(Tokeniser):
    """OpenAI's BPE encodings. Subclasses set the encoding."""
    encoding: str

    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding(self.encoding)
        self.base_size = self.enc.n_vocab

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def encode_batch(self, texts):
        return self.enc.encode_ordinary_batch(texts)

    def decode(self, ids):
        return self.enc.decode([i for i in ids if i < self.base_size])


@register
class TiktokenGPT2(Tiktoken):
    """GPT-2's 50,257-token BPE."""
    name = "tiktoken_gpt2"
    encoding = "gpt2"


@register
class TiktokenCL100k(Tiktoken):
    """GPT-4's 100,256-token BPE."""
    name = "tiktoken_cl100k"
    encoding = "cl100k_base"


@register
class Bytes(Tokeniser):
    """UTF-8 bytes: 256 symbols and no learned vocabulary."""
    name = "bytes"
    base_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")
