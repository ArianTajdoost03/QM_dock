from dataclasses import replace

import numpy as np
from rdkit import Chem

from qmdock.chem.atomtypes import score_types
from qmdock.pipeline.fast import Selection, pick_device
from qmdock.qm.pool import log
from qmdock.search.poses import PoseSet
from qmdock.search.scoring import Scorer

MAX_MAPPINGS = 64


def skeleton(mol):
    rw = Chem.RWMol()
    index = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            index[atom.GetIdx()] = rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in index and j in index:
            rw.AddBond(index[i], index[j], Chem.BondType.SINGLE)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def heavy_mappings(template, state):
    matches = skeleton(template).GetSubstructMatches(skeleton(state), uniquify=False, maxMatches=MAX_MAPPINGS)
    if not matches:
        raise ValueError("protonation states do not share a heavy-atom skeleton; run them separately")
    return np.array(matches, dtype=int)


def hydrogens_by_parent(mol):
    out = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            out.setdefault(atom.GetNeighbors()[0].GetIdx(), []).append(atom.GetIdx())
    return out


def transfer_exact(lig_t, lig_s, poses, mapping):
    flat = Chem.RemoveHs(lig_s.mol)
    s_heavy = [a.GetIdx() for a in lig_s.mol.GetAtoms() if a.GetAtomicNum() > 1]
    t_heavy = np.where(lig_t.heavy)[0]
    if flat.GetNumAtoms() != len(s_heavy):
        raise ValueError("cannot rebuild hydrogens for this protonation state")
    coords = np.zeros((len(poses), lig_s.n_atoms, 3))
    for p in range(len(poses)):
        conf = Chem.Conformer(len(s_heavy))
        for i, xyz in enumerate(poses.coords[p][t_heavy][mapping]):
            conf.SetAtomPosition(i, [float(v) for v in xyz])
        mol = Chem.Mol(flat)
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        full = Chem.AddHs(mol, addCoords=True)
        xyz_full = full.GetConformer().GetPositions()
        for i, idx in enumerate(s_heavy):
            coords[p, idx] = xyz_full[i]
        h_new, h_old = hydrogens_by_parent(full), hydrogens_by_parent(lig_s.mol)
        for i, idx in enumerate(s_heavy):
            for a, b in zip(h_new.get(i, []), h_old.get(idx, [])):
                coords[p, b] = xyz_full[a]
    return coords


def kabsch_batch(P, Q):
    pm = P.mean(axis=1, keepdims=True)
    qm = Q.mean(axis=0)
    Pc, Qc = P - pm, Q - qm
    H = np.einsum("cni,nj->cij", Pc, Qc)
    U, _, Vt = np.linalg.svd(H)
    V, Ut = Vt.transpose(0, 2, 1), U.transpose(0, 2, 1)
    D = np.ones((len(P), 3))
    D[:, 2] = np.sign(np.linalg.det(V @ Ut))
    R = V @ (D[:, :, None] * Ut)
    moved = np.einsum("cij,cnj->cni", R, Pc) + qm
    rmsd = np.sqrt(((moved - Q) ** 2).sum(-1).mean(-1))
    return rmsd, R, pm[:, 0, :], qm


def transfer_pose(target_heavy, conf_heavy, conf_all, mappings):
    best = (np.inf, None, None, None)
    for m in mappings:
        rmsd, R, pm, qm = kabsch_batch(conf_heavy, target_heavy[m])
        c = int(np.argmin(rmsd))
        if rmsd[c] < best[0]:
            best = (float(rmsd[c]), c, R[c], (pm[c], qm))
    rmsd, c, R, (pm, qm) = best
    return rmsd, c, (conf_all[c] - pm) @ R.T + qm


def transfer_selection(cfg, receptor, lig_t, lig_s, sel_t, pool):
    import torch

    keys = sorted(lig_s.conf_e)
    mappings = heavy_mappings(lig_t.mol, lig_s.mol)
    s_heavy = np.where(lig_s.heavy)[0]
    t_heavy = np.where(lig_t.heavy)[0]
    conf_all = lig_s.conf_coords[keys]
    conf_heavy = conf_all[:, s_heavy, :]
    poses = sel_t.poses
    P = len(poses)
    conf = np.zeros(P, dtype=int)
    rmsds = np.zeros(P)
    if sel_t.flex:
        coords = transfer_exact(lig_t, lig_s, poses, mappings[0])
        conf[:] = keys[0]
    else:
        coords = np.zeros((P, lig_s.n_atoms, 3))
        for p in range(P):
            rmsd, c, xyz = transfer_pose(poses.coords[p][t_heavy], conf_heavy, conf_all, mappings)
            coords[p], conf[p], rmsds[p] = xyz, keys[c], rmsd

    soft = replace(cfg, clash_heavy=cfg.clash_heavy * pool.clash_scale * 0.95,
                   clash_hydrogen=cfg.clash_hydrogen * pool.clash_scale * 0.95,
                   clash_hh=cfg.clash_hh * pool.clash_scale * 0.95)
    device = pick_device(cfg.device)
    clashes = np.zeros(P, dtype=bool)
    shift = np.zeros(P)
    for site in np.unique(poses.site):
        idx = np.where(poses.site == site)[0]
        env = receptor.environment(pool.centers[int(site)], cfg.search_radius + pool.extent + cfg.env_margin)
        lig_types, env_types = score_types(receptor, env, lig_s.mol, cfg)
        scorer = Scorer(receptor.elements[env], receptor.coords[env], lig_s.elements, device, soft, lig_types, env_types)
        base = None
        if cfg.rescore_states and lig_types is not None:
            base_types, _ = score_types(receptor, env, lig_t.mol, cfg)
            base = Scorer(receptor.elements[env], receptor.coords[env], lig_t.elements, device, soft, base_types, env_types)
        step = max(1, scorer.chunk(False, True))
        with torch.no_grad():
            for s in range(0, len(idx), step):
                chunk = idx[s:s + step]
                X = torch.as_tensor(coords[chunk], dtype=torch.float32, device=device)
                clashes[chunk] = scorer.evaluate(X, full=True)[1].cpu().numpy()
                if base is not None:
                    Xb = torch.as_tensor(poses.coords[chunk], dtype=torch.float32, device=device)
                    shift[chunk] = (scorer.evaluate(X, full=False)[0] - base.evaluate(Xb, full=False)[0]).cpu().numpy()

    rejected = {}
    for p in range(P):
        if rmsds[p] > cfg.transfer_rmsd:
            rejected[p] = f"heavy-atom RMSD {rmsds[p]:.2f}"
        elif clashes[p]:
            rejected[p] = "clash"
    new = PoseSet(coords, conf, poses.score + shift, poses.site.copy())
    first = [p for p in sel_t.first if p not in rejected]
    log(f"  transferred {P - len(rejected)}/{P} poses (max heavy-atom RMSD {rmsds.max():.2f} A, "
        f"{sum(1 for r in rejected.values() if r == 'clash')} clashes)")
    if cfg.rescore_states:
        log(f"  fast scores rescored with this state's own atom types (shift {shift.mean():+.2f} on average, "
            f"range {shift.min():+.2f} to {shift.max():+.2f})")
    info = {"transfer_rejected": len(rejected), "max_transfer_rmsd": float(rmsds.max())}
    return Selection(new, first, sel_t.groups, sel_t.dist, rejected, sel_t.flex, sel_t.origin,
                     sel_t.centers), info
