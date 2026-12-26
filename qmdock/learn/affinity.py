import json
import os

import numpy as np
import pandas as pd

from qmdock.chem.atomtypes import score_types
from qmdock.learn import extra
from qmdock.learn.apply import resolve
from qmdock.learn.features import pose_features

TERMS = ["steric_g1", "steric_g2", "repulsion", "hbond", "hbond_strict", "hydrophobic", "metal_reach", "metal_pen",
         "n_metal_bound", "min_metal_dist", "elec", "desolv", "n_contacts4", "n_contacts6", "mean_count8",
         "frac_buried", "polar_unsat", "apolar_exposed", "polar_to_apolar"]
SIZE = ["n_heavy", "n_rot", "n_polar", "lig_abs_charge", "metal_Z", "n_metals_env"]
PER_HEAVY = ["steric_g1", "steric_g2", "hbond", "hydrophobic", "metal_reach", "desolv", "n_contacts4", "n_contacts6",
             "polar_unsat", "apolar_exposed"]
_CACHE = {}


def add_features(frame):
    frame = frame.copy()
    n = frame["n_heavy"].clip(lower=1)
    cols = [c for c in SIZE + TERMS if c in frame]
    for c in PER_HEAVY:
        if c in frame:
            frame[c + "_per_heavy"] = frame[c] / n
            cols.append(c + "_per_heavy")
    cols += [c for c in extra.names() if c in frame]
    return frame, cols


def design(frame, cols, medians):
    X = frame[cols].to_numpy(float)
    bad = ~np.isfinite(X)
    if bad.any():
        X = np.where(bad, np.asarray(medians, float)[None, :], X)
    return X


class GBM:
    def __init__(self, seed=7):
        self.params = dict(objective="regression", num_leaves=7, learning_rate=0.03, min_data_in_leaf=20,
                           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
                           seed=seed, num_threads=0)
        self.booster = None
        self.fine = None
        self.col = None

    def fit(self, X, y):
        import lightgbm as lgb
        self.booster = lgb.train(self.params, lgb.Dataset(X, label=y), num_boost_round=400)
        return self

    def predict(self, X):
        base = self.booster.predict(X)
        if self.fine is None or self.col is None:
            return base
        mask = X[:, self.col] > 0
        if mask.any():
            base[mask] = self.fine.predict(X[mask])
        return base


class GBMMetal(GBM):
    def __init__(self, col, rounds=150, lr=0.01, seed=7):
        super().__init__(seed)
        self.col, self.rounds, self.lr = col, rounds, lr

    def fit(self, X, y):
        import lightgbm as lgb
        super().fit(X, y)
        mask = X[:, self.col] > 0
        if mask.sum() >= 30:
            params = dict(self.params, learning_rate=self.lr, min_data_in_leaf=10)
            self.fine = lgb.train(params, lgb.Dataset(X[mask], label=y[mask]), num_boost_round=self.rounds,
                                  init_model=self.booster)
        return self


def save_model(prefix, cols, medians, model):
    model.booster.save_model(prefix + "_gbmmetal_base.txt")
    if model.fine is not None:
        model.fine.save_model(prefix + "_gbmmetal_fine.txt")
    meta = {"cols": list(cols), "medians": [float(m) for m in medians], "metal_col": int(model.col)}
    with open(prefix + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)


class AffinityModel:
    def __init__(self, cols, medians, base, fine, metal_col):
        self.cols = cols
        self.medians = np.asarray(medians, float)
        self.model = GBM()
        self.model.booster, self.model.fine, self.model.col = base, fine, metal_col

    @classmethod
    def load(cls, prefix):
        import lightgbm as lgb
        prefix = resolve(prefix)
        if prefix not in _CACHE:
            with open(prefix + "_meta.json") as fh:
                meta = json.load(fh)
            base_path = prefix + "_gbmmetal_base.txt"
            fine_path = prefix + "_gbmmetal_fine.txt"
            if not os.path.exists(base_path):
                base_path, fine_path = prefix + "_gbm.txt", ""
            fine = lgb.Booster(model_file=fine_path) if os.path.exists(fine_path) else None
            _CACHE[prefix] = cls(meta["cols"], meta["medians"], lgb.Booster(model_file=base_path), fine, meta.get("metal_col"))
        return _CACHE[prefix]

    def predict_frame(self, frame):
        frame, _ = add_features(frame.reset_index(drop=True))
        missing = [c for c in self.cols if c not in frame]
        if missing:
            raise ValueError("the affinity model needs features this version does not compute: %s" % missing[:5])
        return self.model.predict(design(frame, self.cols, self.medians))


def pose_row(cfg, receptor, lig, coords):
    center = coords[lig.heavy].mean(axis=0)
    extent = float(np.linalg.norm(coords - coords.mean(axis=0), axis=1).max())
    env = receptor.environment(center, cfg.search_radius + extent + cfg.env_margin)
    lig_types, env_types = score_types(receptor, env, lig.mol, cfg)
    feats = pose_features(coords[None], lig.elements, lig_types, receptor.coords[env], receptor.elements[env],
                          env_types, center, np.array([np.nan]), None)
    row = {k: float(v[0]) for k, v in feats.items()}
    row["n_rot"] = float(len(lig.rotors))
    return row


def predict_poses(cfg, receptor, lig, coords_list):
    model = AffinityModel.load(cfg.affinity_model)
    frame = pd.DataFrame([pose_row(cfg, receptor, lig, c) for c in coords_list])
    return model.predict_frame(frame)
