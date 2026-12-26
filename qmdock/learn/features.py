"""Per-pose features for the learned re-scorer (numpy/scipy only, no GPU).

The GPU search scores a pose with one weighted sum of fixed terms. Here every term is returned on its own, together
with burial, unsatisfied-polar, metal-geometry, strain and pool-consensus features, so a model can learn how much each
one matters (and when) from the benchmark poses whose RMSD to the crystal pose is known.
"""
import numpy as np
from scipy.spatial.distance import cdist

from qmdock.chem.elements import METALS, VDW_RADII
from qmdock.learn import extra
from qmdock.search import terms

BURIAL_RADIUS = 8.0
BURIED_COUNT = 40
EXPOSED_COUNT = 20
HBOND_STRICT = 3.2
REL_COLUMNS = ("steric_g1", "steric_g2", "repulsion", "hbond", "hydrophobic", "metal_reach", "n_contacts4",
               "polar_unsat", "apolar_exposed", "strain", "elec", "desolv", "frac_buried")


def _relu(x):
    return np.maximum(x, 0.0)


def _ramp(x):
    return np.clip(x, 0.0, 1.0)


def heavy_rmsd_matrix(heavy):
    """Plain (non symmetry aware) heavy-atom RMSD between all pose pairs; used only for consensus density."""
    n = len(heavy)
    flat = heavy.reshape(n, -1)
    return np.sqrt(cdist(flat, flat, "sqeuclidean") / heavy.shape[1])


def consensus_features(heavy):
    d = heavy_rmsd_matrix(heavy)
    return {"dens_1A": (d < 1.0).sum(1) - 1, "dens_2A": (d < 2.0).sum(1) - 1,
            "dens_soft": np.exp(-(d / 1.5) ** 2).sum(1) - 1.0}


def metal_of(env_el, env_xyz, center, limit=12.0):
    idx = [i for i, e in enumerate(env_el) if e in METALS]
    if not idx:
        return None, 0, np.nan
    d = np.linalg.norm(env_xyz[idx] - np.asarray(center), axis=1)
    k = int(np.argmin(d))
    return str(env_el[idx[k]]), len(idx), float(d[k])


def pose_features(poses, lig_el, lig_types, env_xyz, env_el, env_types, center, fast_score, strain=None):
    """poses (P, N, 3) all ligand atoms; env_* describe receptor atoms (any, hydrogens are dropped here);
    lig_types / env_types as built by qmdock.chem.atomtypes (may be None). Returns {name: array(P)}."""
    poses = np.asarray(poses, float)
    P = len(poses)
    lig_el = np.asarray(lig_el)
    env_el = np.asarray(env_el)
    lh = np.where(lig_el != "H")[0]
    eh = np.where(env_el != "H")[0]
    X = poses[:, lh]
    E = np.asarray(env_xyz, float)[eh]
    le, ee = lig_el[lh], env_el[eh]
    n, m = len(lh), len(eh)
    lig_r = np.array([VDW_RADII.get(e, 1.7) for e in le])
    env_r = np.array([VDW_RADII.get(e, 1.7) for e in ee])
    rsum = lig_r[:, None] + env_r[None, :]
    env_metal = np.array([e in METALS for e in ee])
    typed = lig_types is not None and env_types is not None
    w_metal = np.asarray(lig_types.metal_weight, float)[lh] if typed else np.isin(le, ("N", "O", "S")).astype(float)
    coord = (w_metal > 0)[:, None] & env_metal[None, :]
    polar = np.isin(le, ("N", "O", "S"))
    donor = np.asarray(lig_types.donor, bool)[lh] if typed else np.zeros(n, bool)
    acceptor = np.asarray(lig_types.acceptor, bool)[lh] if typed else np.zeros(n, bool)
    apolar = np.asarray(lig_types.hydrophobic, bool)[lh] if typed else (le == "C")
    q_l = np.asarray(lig_types.charge, float)[lh] if typed else np.zeros(n)
    env_polar = np.isin(ee, ("N", "O", "S")) & ~env_metal
    hb = hy = q_e = free = None
    if typed:
        d_e, a_e = np.asarray(env_types.donor, bool)[eh], np.asarray(env_types.acceptor, bool)[eh]
        hb = ((donor[:, None] & a_e[None, :]) | (acceptor[:, None] & d_e[None, :])).astype(float)
        hy = (apolar[:, None] & np.asarray(env_types.hydrophobic, bool)[eh][None, :]).astype(float)
        q_e = np.asarray(env_types.charge, float)[eh]
        free = np.asarray(env_types.metal_free, float)[eh]
    out = {k: np.zeros(P) for k in (
        "steric_g1", "steric_g2", "repulsion", "hbond", "hbond_strict", "hydrophobic", "metal_reach", "metal_pen",
        "n_metal_bound", "min_metal_dist", "elec", "desolv", "n_contacts4", "n_contacts6", "mean_count8",
        "frac_buried", "polar_unsat", "apolar_exposed", "polar_to_apolar", "centroid_dist", "metal_centroid_dist")}
    out["min_metal_dist"][:] = 9.0
    metal_idx = np.where(env_metal)[0]
    desolv_coef = polar * (1.0 + np.abs(q_l))
    step = max(1, int(4e6 // max(1, n * m)))
    for s in range(0, P, step):
        sl = slice(s, s + step)
        d = np.linalg.norm(X[sl][:, :, None, :] - E[None, None, :, :], axis=-1)
        sv = d - rsum[None]
        ok = ~coord[None]
        out["steric_g1"][sl] = -(np.exp(-(sv / 0.5) ** 2) * ok).sum((1, 2))
        out["steric_g2"][sl] = -(np.exp(-((sv - 3.0) / 2.0) ** 2) * ok).sum((1, 2))
        out["repulsion"][sl] = (_relu(-sv) ** 2 * ok).sum((1, 2))
        out["metal_pen"][sl] = (5.0 * _relu(1.8 - d) ** 2 * coord[None]).sum((1, 2))
        if hb is not None:
            ramp_h = _ramp((terms.HBOND_FAR - d) / (terms.HBOND_FAR - terms.HBOND_NEAR))
            out["hbond"][sl] = (hb[None] * ramp_h).sum((1, 2))
            out["hbond_strict"][sl] = ((hb[None] > 0) & (d < HBOND_STRICT)).sum((1, 2))
            out["hydrophobic"][sl] = (hy[None] * _ramp((terms.HYDROPHOBIC_FAR - sv)
                                                       / (terms.HYDROPHOBIC_FAR - terms.HYDROPHOBIC_NEAR))).sum((1, 2))
            inv = 1.0 / (_relu(d - terms.ELEC_MIN) + terms.ELEC_MIN) - 1.0 / terms.ELEC_CUTOFF
            out["elec"][sl] = (q_l[None, :, None] * q_e[None, None, :] * inv * _ramp(terms.ELEC_CUTOFF - d)).sum((1, 2))
            burial = _ramp((terms.DESOLV_FAR - d) / (terms.DESOLV_FAR - terms.DESOLV_NEAR))
            out["desolv"][sl] = (desolv_coef[None, :, None] * burial).sum((1, 2)) / terms.DESOLV_NORM
        out["n_contacts4"][sl] = (d < 4.0).sum((1, 2))
        out["n_contacts6"][sl] = (d < 6.0).sum((1, 2))
        count8 = (d < BURIAL_RADIUS).sum(2)
        out["mean_count8"][sl] = count8.mean(1)
        buried = count8 >= BURIED_COUNT
        out["frac_buried"][sl] = buried.mean(1)
        out["apolar_exposed"][sl] = (apolar[None] & (count8 < EXPOSED_COUNT)).sum(1)
        partner = (d < 3.5) & (env_polar[None, None, :] | env_metal[None, None, :])
        satisfied = partner.any(2)
        out["polar_unsat"][sl] = (polar[None] & buried & ~satisfied).sum(1)
        near_polar = ((d < 4.0) & env_polar[None, None, :]).sum(2)
        near_apolar = ((d < 4.0) & ~env_polar[None, None, :] & ~env_metal[None, None, :]).sum(2)
        out["polar_to_apolar"][sl] = (polar[None] & (near_apolar > 0) & (near_polar == 0)).sum(1)
        if len(metal_idx):
            dm = d[:, :, metal_idx]
            reach = w_metal[None, :, None] * np.exp(-((dm - terms.METAL_DISTANCE) / terms.METAL_WIDTH) ** 2)
            total = reach.sum(1)
            if free is None:
                out["metal_reach"][sl] = total.sum(1)
            else:
                f = free[metal_idx][None, :]
                out["metal_reach"][sl] = (f * np.tanh(total / (f + 1e-6))).sum(1)
            donors = w_metal > 0
            out["n_metal_bound"][sl] = ((dm < 2.6) & donors[None, :, None]).any(1).sum(1)
            if donors.any():
                out["min_metal_dist"][sl] = dm[:, donors, :].min((1, 2))
    cen = X.mean(1)
    out["centroid_dist"] = np.linalg.norm(cen - np.asarray(center), axis=1)
    if len(metal_idx):
        out["metal_centroid_dist"] = np.linalg.norm(cen[:, None, :] - E[metal_idx][None], axis=-1).min(1)
    else:
        out["metal_centroid_dist"][:] = 20.0
    fast = np.asarray(fast_score, float)
    out["fast_score"] = fast
    out["fast_gap"] = fast - fast.min()
    out["fast_z"] = (fast - fast.mean()) / (fast.std() + 1e-9)
    out["fast_rank_pct"] = np.argsort(np.argsort(fast)) / max(1, P - 1)
    out["strain"] = np.full(P, np.nan) if strain is None else np.asarray(strain, float)
    out.update(consensus_features(X))
    out.update(extra.compute(extra.Context(X, le, E, ee, lig_types, env_types, np.asarray(center, float), lh, eh), out))
    symbol, n_metals, _ = metal_of(env_el, np.asarray(env_xyz, float), center)
    out["metal_Z"] = np.full(P, terms_atomic(symbol))
    out["n_metals_env"] = np.full(P, float(n_metals))
    out["n_heavy"] = np.full(P, float(n))
    out["n_polar"] = np.full(P, float(polar.sum()))
    out["lig_abs_charge"] = np.full(P, float(np.abs(q_l).sum()))
    for name in REL_COLUMNS:
        v = out[name]
        out[name + "_rel"] = v - np.nanmedian(v) if np.isfinite(v).any() else v
    return out


def terms_atomic(symbol):
    from qmdock.chem.elements import ATOMIC_NUMBER
    return float(ATOMIC_NUMBER.get(symbol, 0)) if symbol else 0.0


def feature_matrix(features, names=None):
    names = names or sorted(features)
    return names, np.column_stack([np.asarray(features[k], float) for k in names])
