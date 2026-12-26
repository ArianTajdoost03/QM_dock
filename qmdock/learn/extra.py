import importlib
import pkgutil
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

NAME = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED = {"id", "pool_index", "rmsd", "metal", "logKd", "pool_best_rmsd", "run", "n_rot", "pkd_pred"}
_REGISTRY = []
_STATE = {"loaded": False}


@dataclass
class Context:
    poses: np.ndarray
    lig_el: np.ndarray
    env_xyz: np.ndarray
    env_el: np.ndarray
    lig_types: Any
    env_types: Any
    center: np.ndarray
    lig_index: np.ndarray
    env_index: np.ndarray


def feature(*names):
    def wrap(fn):
        taken = {n for _, group in _REGISTRY for n in group}
        for n in names:
            if not NAME.match(n) or n in RESERVED:
                raise ValueError("invalid feature name %r: use lower-case letters, digits and _, not a reserved column" % n)
            if n in taken:
                raise ValueError("feature %r is registered twice" % n)
        _REGISTRY.append((fn, tuple(names)))
        return fn
    return wrap


def load():
    if _STATE["loaded"]:
        return
    _STATE["loaded"] = True
    from qmdock.learn import plugins
    for module in sorted(m.name for m in pkgutil.iter_modules(plugins.__path__) if not m.name.startswith("_")):
        importlib.import_module("qmdock.learn.plugins." + module)


def names():
    load()
    return [n for _, group in _REGISTRY for n in group]


def compute(ctx, existing):
    load()
    n_poses = len(ctx.poses)
    out = {}
    for fn, group in _REGISTRY:
        result = fn(ctx)
        if set(result) != set(group):
            raise ValueError("%s must return exactly the features %s, got %s" % (fn.__name__, list(group), sorted(result)))
        for n in group:
            if n in existing or n in out:
                raise ValueError("feature %r collides with an existing column" % n)
            values = np.asarray(result[n], float)
            if values.shape != (n_poses,):
                raise ValueError("feature %r must have shape (%d,), got %s" % (n, n_poses, values.shape))
            out[n] = values
    return out
