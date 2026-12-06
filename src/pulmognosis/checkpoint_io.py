"""Checkpoint files that are safe to open.

A `.pt` file is a pickle, and unpickling can run any code the file's author put in it. Checkpoints travel between
machines (server, zip, laptop), so this project only writes plain data into them - tensors, numbers, strings, lists
and dicts - and reads them back with `weights_only=True`, which refuses everything else.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def plain(obj):
    """`obj` with numpy scalars / arrays / paths turned into plain Python (via a JSON round trip)."""
    def convert(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        if isinstance(o, (set, frozenset, tuple)):
            return list(o)
        return str(o)

    return json.loads(json.dumps(obj, default=convert))


def load_checkpoint_file(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Read a checkpoint written by this project. Anything in it that is not plain data raises instead of running."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:  # pickle.UnpicklingError, RuntimeError, ...
        raise ValueError(f"{path} is not a checkpoint written by this project (or is damaged): {type(exc).__name__}: {exc}") from exc
