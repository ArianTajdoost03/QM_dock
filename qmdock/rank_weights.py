import json
import os

import numpy as np

DEFAULTS = {"w_strain": 1.0, "w_fast": 0.0, "w_penalty": 1.0, "a_site": 1.0, "a_rest": 1.0}


def load_rank_weights(path):
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError("rank weights file not found: %s" % path)
    with open(path) as handle:
        raw = json.load(handle)
    out = {key: float(raw.get("global", raw).get(key, default)) for key, default in DEFAULTS.items()}
    out["metal"] = {m: float(v["a_site"]) for m, v in raw.get("metal", {}).items() if "a_site" in v}
    return out


def used_columns(df):
    def pick(*names):
        out = None
        for name in names:
            if name in df:
                out = df[name] if out is None else out.fillna(df[name])
        return out if out is not None else np.nan
    return pick("e_int_final", "e_int_relaxed", "e_int"), pick("strain_final", "strain_relaxed", "strain")


def rank_scores(df, weights, metal=None):
    if weights is None:
        return df["e_final"]
    e_int, strain = used_columns(df)
    a_site = weights["metal"].get(metal, weights["a_site"]) if metal else weights["a_site"]
    site = df["e_int_site"].fillna(0.0) if "e_int_site" in df else 0.0
    rest = df["e_int_rest"].fillna(0.0) if "e_int_rest" in df else 0.0
    return (e_int + (a_site - 1.0) * site + (weights["a_rest"] - 1.0) * rest + weights["w_strain"] * strain
            + weights["w_fast"] * df["fast_score"])
