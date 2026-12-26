"""Model architectures. Every model inherits from maribuild.models.gpt.GPT."""

import json
from pathlib import Path


def load_package(path) -> "GPT":
    """Load a package written by maribuild train publish for one of this
    package's own architectures. GPT-2 format packages load with transformers."""
    from safetensors.torch import load_model

    from maribuild.train.schema import ModelDimensions
    from .registry import find
    config = json.loads((Path(path) / "config.json").read_text())
    if config.get("library") != "architectures":
        raise ValueError(f"{path} is a {config.get('model_type')} package; load it with transformers")
    _, cls = find(config["architectures"][0])
    model = cls(ModelDimensions(**config["dimensions"]), config["vocab_size"])
    load_model(model, str(Path(path) / "model.safetensors"))
    return model.eval()
