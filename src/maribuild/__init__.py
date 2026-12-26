"""maribuild: small open implementations of common language-model architectures,
with open training data and provenance at every stage."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bayis-maribuild")
except PackageNotFoundError:          # running from a source tree without installing
    __version__ = "0.0.0"
