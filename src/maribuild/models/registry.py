"""Every model class in the package.

A model is any subclass of maribuild.models.gpt.GPT defined in a module of
this package (other than the tooling modules below). Its name is
"module:Class" and its import path "maribuild.models.module:Class".
"""

import importlib
import inspect
import pkgutil

from maribuild import models
from maribuild.models.gpt import GPT

TOOLING = {"cli", "graph", "registry"}


def all_models() -> dict[str, type]:
    found = {}
    for info in pkgutil.iter_modules(models.__path__):
        if info.name.startswith("_") or info.name in TOOLING:
            continue
        module = importlib.import_module(f"maribuild.models.{info.name}")
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, GPT) and cls.__module__ == module.__name__:
                found[f"{info.name}:{name}"] = cls
    return found


def find(name: str) -> tuple[str, type]:
    """Accept "gpt:GPT", "maribuild.models.gpt:GPT" or a bare class name."""
    found = all_models()
    key = name.removeprefix("maribuild.models.")
    if key in found:
        return f"maribuild.models.{key}", found[key]
    matches = [k for k in found if k.split(":")[1] == name]
    if len(matches) == 1:
        return f"maribuild.models.{matches[0]}", found[matches[0]]
    raise SystemExit(f"no single model named {name}; see maribuild models list")
