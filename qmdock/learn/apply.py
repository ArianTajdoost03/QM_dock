import os

import numpy as np

from qmdock.chem.atomtypes import score_types
from qmdock.chem.strain import pose_energies
from qmdock.learn.features import pose_features
from qmdock.learn.ranker import Ranker
from qmdock.qm.pool import log
from qmdock.search.poses import PoseSet

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CACHE = {}


def resolve(path):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(ROOT, path)


def energy_like(model_score, fast_score):
    z = (model_score - model_score.mean()) / (model_score.std() + 1e-9)
    return fast_score.mean() - z * (fast_score.std() + 1e-9)


def load_ranker(path):
    path = resolve(path)
    if path not in _CACHE:
        _CACHE[path] = Ranker.load(path)
    return _CACHE[path]


def pose_strain(mol, coords):
    try:
        e = pose_energies(mol, coords)
    except Exception:
        return None
    return None if e is None or not np.isfinite(e).all() else e - e.min()


def rescore_pool(cfg, receptor, lig, pool, model=None):
    model = model or load_ranker(cfg.learned_model)
    poses = pool.poses
    new = poses.score.astype(float).copy()
    for site in np.unique(poses.site):
        idx = np.where(poses.site == site)[0]
        idx = idx[np.argsort(poses.score[idx])][:cfg.learned_top]
        center = np.array(pool.centers[int(site)], float)
        env = receptor.environment(center, cfg.search_radius + pool.extent + cfg.env_margin)
        lig_types, env_types = score_types(receptor, env, lig.mol, cfg)
        coords, fast = poses.coords[idx], poses.score[idx].astype(float)
        strain = pose_strain(lig.mol, coords)
        feats = pose_features(coords, lig.elements, lig_types, receptor.coords[env], receptor.elements[env],
                              env_types, center, fast, strain)
        feats["n_rot"] = np.full(len(idx), float(len(lig.rotors)))
        missing = [f for f in model.features if f not in feats]
        if missing:
            raise ValueError("learned model needs features this version does not compute: %s" % missing[:5])
        score = model.booster.predict(np.column_stack([feats[f] for f in model.features]))
        learned = energy_like(score, fast)
        rest = np.setdiff1d(np.where(poses.site == site)[0], idx)
        new[idx] = learned
        if len(rest):
            new[rest] = learned.max() + 1.0 + (poses.score[rest] - poses.score[idx].min())
        moved = int(np.argmin(learned) != np.argmin(fast))
        log(f"  learned re-scorer: {len(idx)} poses rescored at site {site}, best pose {'changed' if moved else 'unchanged'}")
    return PoseSet(poses.coords, poses.conf, new, poses.site, poses.diag)
