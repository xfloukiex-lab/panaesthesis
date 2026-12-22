"""Panaesthesis. Raw model interfaces import independently of measurement plugins."""

from importlib import import_module


def __getattr__(name):
    if name in __all__:
        obj = import_module("." + name, __name__)
        globals()[name] = obj
        return obj
    raise AttributeError(name)


__version__ = "0.14.3"
__all__ = [
    "cli",
    "compare",
    "equations",
    "family",
    "field",
    "intervene",
    "live",
    "models",
    "monitor",
    "portrait",
    "runspec",
    "sites",
    "stimuli",
    "weave",
]
