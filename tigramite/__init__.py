"""Tigramite: causal inference for time series."""
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("tigramite")
except _PackageNotFoundError:  # running from a source tree without install
    __version__ = "unknown"
