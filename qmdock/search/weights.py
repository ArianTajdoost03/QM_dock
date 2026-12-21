import json
import os
from dataclasses import replace

import numpy as np

from qmdock.chem.elements import METALS

CONFIG_KEYS = {"gauss1": "gauss1_weight", "gauss2": "gauss2_weight", "repulsion": "repulsion_weight",
               "metal": "metal_weight", "hbond": "hbond_weight", "hydrophobic": "hydrophobic_weight",
               "elec": "elec_weight"}


def load_search_weights(path):
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError("search weights file not found: %s" % path)
    with open(path) as handle:
        raw = json.load(handle)
    unknown = [k for block in [raw.get("global", {})] + list(raw.get("metal", {}).values()) for k in block
               if k not in CONFIG_KEYS]
    if unknown:
        raise ValueError("unknown search weight names: %s" % ", ".join(sorted(set(unknown))))
    return {"global": {k: float(v) for k, v in raw.get("global", {}).items()},
            "metal": {m: {k: float(v) for k, v in block.items()} for m, block in raw.get("metal", {}).items()}}


def nearest_metal(elements, coords, center, limit):
    metals = np.nonzero(np.isin(elements, METALS))[0]
    if not len(metals):
        return None
    dist = np.linalg.norm(coords[metals] - np.asarray(center), axis=1)
    best = int(np.argmin(dist))
    return str(elements[metals[best]]) if dist[best] <= limit else None


def apply_search_weights(cfg, weights, metal):
    if not weights:
        return cfg
    merged = dict(weights["global"])
    if metal is not None:
        merged.update(weights["metal"].get(metal, {}))
    if not merged:
        return cfg
    return replace(cfg, **{CONFIG_KEYS[k]: v for k, v in merged.items()})
