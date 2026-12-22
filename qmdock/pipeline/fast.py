import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

from qmdock.chem.anchor import build_anchor
from qmdock.chem.atomtypes import score_types
from qmdock.chem.receptor import find_surface_sites
from qmdock.config import LARGE_RADIUS, POOL_FILE
from qmdock.pipeline.ligandprep import prepare_conformers
from qmdock.qm.pool import log
from qmdock.search.clustering import cluster_poses, pairwise_rmsd, representatives
from qmdock.search.poses import PoseSet, diverse
from qmdock.search.sampling import search
from qmdock.search.scoring import Scorer
from qmdock.search.torsions import TorsionModel


@dataclass
class Pool:
    poses: PoseSet
    centers: list
    extent: float
    clash_scale: float = 1.0


@dataclass
class Selection:
    poses: PoseSet
    first: list
    groups: list = None
    dist: np.ndarray = None
    rejected: dict = field(default_factory=dict)
    flex: bool = False
    origin: list = None
    centers: list = None


def pick_device(name):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ligand_extent(lig):
    pos = lig.mol.GetConformer().GetPositions()
    return float(np.linalg.norm(pos - pos.mean(axis=0), axis=1).max())


def centers_for(cfg, receptor, lig):
    centers = list(cfg.centers)
    if not centers and cfg.auto_sites:
        centers = find_surface_sites(receptor, cfg.auto_sites, cfg.search_radius * 1.5, cfg.seed)
    if not centers:
        centers = [tuple(lig.mol.GetConformer().GetPositions().mean(axis=0))]
        log(f"no site given, using ligand.sdf centroid {np.round(centers[0], 2)}")
    return centers


def guarded_search(cfg, make_scorer, run, device):
    current = cfg
    for attempt in range(3):
        try:
            return run(make_scorer(current), current)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or attempt == 2:
                raise
            if device.type == "cuda":
                import torch

                torch.cuda.empty_cache()
            changes = {"pair_budget": current.pair_budget / 2}
            if attempt == 1:
                changes["grid_spacing"] = 0.0
            current = replace(current, **changes)
            log(f"  GPU out of memory; retrying with pair budget {current.pair_budget:.2g}"
                + (" and without the energy grid" if attempt == 1 else ""))


def scaled_search_config(cfg, lig):
    if not cfg.auto_scale or not lig.rotors:
        return cfg
    dof = 6 + len(lig.rotors)
    ratio = dof / float(cfg.scale_ref_dof)
    s = min(ratio, cfg.scale_max)
    changes = {}
    if s > 1.0:
        changes = dict(n_random=int(cfg.n_random * s), n_optimize=int(cfg.n_optimize * s ** 2),
                       opt_steps=int(cfg.opt_steps * s ** 2))
    if cfg.evolve_scale and cfg.evolve_generations and ratio > 1.0:
        e = min(ratio, cfg.evolve_scale)
        changes.update(evolve_generations=int(round(cfg.evolve_generations * e)),
                       evolve_parents=int(round(cfg.evolve_parents * e)), evolve_pool=int(round(cfg.evolve_pool * e)))
    return replace(cfg, **changes) if changes else cfg


def fast_stage(cfg, receptor, lig, centers, warnings):
    device = pick_device(cfg.device)
    scaled = scaled_search_config(cfg, lig)
    if scaled is not cfg:
        log(f"  {6 + len(lig.rotors)} degrees of freedom: search effort scaled to n_random {scaled.n_random}, "
            f"n_optimize {scaled.n_optimize}, opt_steps {scaled.opt_steps}")
        cfg = scaled
    extent = ligand_extent(lig)
    log(f"fast stage on {device}, {len(centers)} site(s)")
    sets, scale_used = [], 1.0
    tors = TorsionModel(lig.rotors, lig.mol, device) if lig.rotors else None
    for i, c in enumerate(centers):
        env = receptor.environment(c, cfg.search_radius + extent + cfg.env_margin)
        lig_types, env_types = score_types(receptor, env, lig.mol, cfg)
        anchor = build_anchor(lig.mol, receptor.elements[env], receptor.coords[env], c, cfg.search_radius, device) if (cfg.metal_anchor or cfg.grow_anchor) and cfg.anchor_fraction > 0 else None
        ps = guarded_search(
            cfg, lambda conf: Scorer(receptor.elements[env], receptor.coords[env], lig.elements, device, conf,
                                     lig_types, env_types),
            lambda scorer, conf: search(scorer, lig.conf_coords, lig.heavy, np.array(c), conf, cfg.seed + i, i, tors, anchor),
            device)
        for factor in (0.9, 0.8, 0.7):
            if len(ps):
                break
            log(f"  no clash-free pose; retrying with clash thresholds scaled by {factor}")
            soft = replace(cfg, clash_heavy=cfg.clash_heavy * factor, clash_hydrogen=cfg.clash_hydrogen * factor,
                           clash_hh=cfg.clash_hh * factor)
            ps = guarded_search(
                soft, lambda conf: Scorer(receptor.elements[env], receptor.coords[env], lig.elements, device, conf,
                                          lig_types, env_types),
                lambda scorer, conf: search(scorer, lig.conf_coords, lig.heavy, np.array(c), conf, cfg.seed + i, i,
                                            tors, anchor),
                device)
            if len(ps):
                scale_used = min(scale_used, factor)
                warnings.append(f"site {i}: poses found only with clash thresholds scaled by {factor}")
        d = ps.diag
        log(f"  site {i} {np.round(c, 1)}: {len(env)} env atoms, {len(ps)} clash-free diverse poses")
        log(f"    random poses clash-free: {100 * d['random_clash_free']:.1f}%, after optimisation: "
            f"{d['optimized_clash_free']}/{d['optimized']}")
        if cfg.void_buriedness > 0 and d["void_points"]:
            log(f"    seed points: {d['void_buried']}/{d['void_points']} buried (buriedness >= {d['void_threshold']:.2f})"
                f", {d['outside_radius']} clash-free poses dropped for leaving the search radius")
        log("    phase seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in d["timings"].items()))
        if cfg.search_radius > LARGE_RADIUS:
            log(f"    WARNING: search radius {cfg.search_radius} A is large; sampling is spread over a big volume. "
                "Use 6-8 A when the site is known")
        if d.get("evolution"):
            e = d["evolution"]
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            log(f"    evolution: {e['generations']} generation(s), {e['children']} children "
                f"({e['mutation']} mutation, {e['crossover']} torsion crossover, {e['snap']} polar snap, "
                f"{e['anchor']} metal anchor), {e['improved']} improved their parent, "
                f"best fast score {fmt(e['best_before'])} -> {fmt(e['best_after'])}")
        if d.get("mutation"):
            m = d["mutation"]
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            log(f"    mutation: {m['rounds']} round(s), {m['children']} children, "
                f"best fast score {fmt(m['best_before'])} -> {fmt(m['best_after'])}")
        if len(ps) == 0:
            worst = np.argsort(-d["partners"])[:8]
            log("    receptor atoms blocking most poses: " + ", ".join(
                f"{receptor.label(env[j])} ({int(d['partners'][j])})" for j in worst if d["partners"][j] > 0))
        sets.append(ps)
    return PoseSet.concat(sets), extent, scale_used


def save_cache(path, lig, pool):
    np.savez(path, conf_coords=lig.conf_coords, conf_keys=np.array(list(lig.conf_e)),
             conf_vals=np.array(list(lig.conf_e.values())), pool_coords=pool.coords, pool_conf=pool.conf,
             pool_score=pool.score, pool_site=pool.site)


def load_cache(path):
    z = np.load(path)
    conf_e = {int(k): float(v) for k, v in zip(z["conf_keys"], z["conf_vals"])}
    return z["conf_coords"], conf_e, PoseSet(z["pool_coords"], z["pool_conf"], z["pool_score"], z["pool_site"])


def get_pool(cfg, receptor, lig, runner, warnings, timings):
    path = os.path.join(cfg.out, POOL_FILE)
    centers = centers_for(cfg, receptor, lig)
    if cfg.reuse_fast and os.path.exists(path):
        coords, conf_e, poses = load_cache(path)
        lig = replace(lig, conf_coords=coords, conf_e=conf_e, e_ref=min(conf_e.values()))
        log(f"reusing fast stage from {path}: {len(poses)} poses, {len(conf_e)} conformers")
        return lig, Pool(poses, centers, ligand_extent(lig))
    lig, seconds = prepare_conformers(cfg, lig, runner)
    timings["prerelax"] = seconds
    t = time.time()
    poses, extent, scale = fast_stage(cfg, receptor, lig, centers, warnings)
    timings["fast"] = time.time() - t
    save_cache(path, lig, poses)
    if len(poses) == 0:
        raise RuntimeError("no clash-free poses found; enlarge --search-radius or relax the clash thresholds")
    return lig, Pool(poses, centers, extent, scale)


def select_poses(cfg, receptor, lig, pool):
    pool_poses = pool.poses
    if cfg.learned_model:
        from qmdock.learn.apply import rescore_pool
        pool_poses = rescore_pool(cfg, receptor, lig, pool)
    order = np.argsort(pool_poses.score)
    groups = dist = None
    if cfg.selection == "cluster":
        origin = [int(i) for i in order[:cfg.cluster_pool]]
        poses = pool_poses.take(origin)
        dist = pairwise_rmsd(poses.coords[:, lig.heavy, :], lig.perms)
        radius = cfg.select_radius or lig.family_radius
        groups = cluster_poses(dist, poses.score, radius)
        first = representatives(groups, cfg.n_qm, dist, cfg.medoid_gap)
        log(f"clustered {len(poses)} poses into {len(groups)} groups (radius {radius:.2f} A); "
            f"{len(first)} representatives go to QM")
    else:
        origin = diverse(pool_poses.coords[:, lig.heavy, :], order, cfg.diversity_rmsd, cfg.n_qm)
        poses = pool_poses.take(origin)
        first = list(range(len(poses)))
    if cfg.fast_only:
        log(f"fast stage only: {len(poses)} poses ranked by fast score")
        return Selection(poses, first, groups, dist, flex=bool(lig.rotors), origin=origin, centers=pool.centers)
    usable = sum(1 for p in first
                 if receptor.build_cluster(poses.coords[p], cfg.shell, cfg.cluster_cap_for(lig.n_atoms), cfg.charged_shell) is not None)
    if usable == 0:
        raise RuntimeError("no eligible receptor unit or residue lies within the shell of any pose")
    log(f"selected {len(first)} poses for QM")
    return Selection(poses, first, groups, dist, flex=bool(lig.rotors), origin=origin, centers=pool.centers)
