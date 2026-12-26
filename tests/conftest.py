"""A toy DataEnvironment built by the real build code, and tiny dimensions."""

import random

import pytest

from maribuild.data import DataSpecification, Source, register_source
from maribuild.data.build import build
from maribuild.train.schema import ModelDimensions, OptimiserConfig, TrainingSpecification

WORDS = "the a cat dog sat ran on under mat log and then".split()


@register_source
class Toy(Source):
    """Short sentences from a twelve-word vocabulary, seven records per group."""
    name = "toy"
    licence = "none"

    def records(self, revision):
        r = random.Random(0)
        for i in range(3000):
            text = " ".join(r.choice(WORDS) for _ in range(r.randint(4, 40))) + "."
            yield {"id": str(i), "group": f"g{i // 7}", "text": text}


@register_source
class Toy2(Toy):
    """The same generator under a second name, for weighting tests."""
    name = "toy2"


SPEC = {"name": "toy", "sources": [{"name": "toy", "weight": 0.75}, {"name": "toy2", "weight": 0.25}],
        "split": {"val": 0.05, "test": 0.05, "seed": 0},
        "tokenisers": [{"name": "bytes"}]}

DIMS = ModelDimensions(d_model=32, n_layers=2, n_heads=2, context=32)
OPT = OptimiserConfig(lr=3e-3, batch_tokens=256, micro_batch=8)


@pytest.fixture(scope="session")
def env_path(tmp_path_factory):
    return build(DataSpecification.model_validate(SPEC), tmp_path_factory.mktemp("data"))


@pytest.fixture
def spec(env_path):
    return TrainingSpecification(plan="test", name="test", environment=str(env_path),
                       tokeniser="bytes", model="maribuild.models.gpt:GPT", dimensions=DIMS,
                       optimiser=OPT, tokens_per_param=0.4, eval_every=10, eval_batches=4,
                                 compile=False)
