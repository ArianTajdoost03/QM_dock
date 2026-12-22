"""Build the training table for the learned re-scorer: one row per pool pose with its features and its RMSD to the
crystal ligand. 
  python learn_table.py --runs runs_s1 runs_s2 --data split_dir --ids ids_213.txt --out learn_table.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem

from attribute_failures import pool_groups, pool_rmsds, reference_for
from bench_common import find_complexes, load_table, read_ids, read_json
from qmdock.chem.atomtypes import score_types
from qmdock.chem.receptor import load_receptor
from qmdock.chem.strain import pose_energies
from qmdock.config import PROTONATED_RECEPTOR_FILE, Config
from qmdock.learn.features import pose_features
from qmdock.pipeline.fast import load_cache
from rmsd import load_mols


def load_cfg(run_dir):
    for path in (os.path.join(run_dir, "config.json"),):
        data = read_json(path)
        if data:
            fields = Config.__dataclass_fields__
            return Config(**{k: v for k, v in data.items() if k in fields})
    return None


def sanitized(mol):
    mol = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
    return mol


def complex_rows(cid, run_dir, crystal, reference, top, strain_on=True):
    groups = pool_groups(run_dir)
    prep = read_json(os.path.join(run_dir, "prep.json")) or {}
    cfg = load_cfg(run_dir)
    if not groups or cfg is None or "center" not in prep:
        return None
    ref_path = prep.get("crystal_ligand")
    ref = load_mols(ref_path if ref_path and os.path.exists(ref_path) else crystal)[0]
    best = None
    for path, states in groups.items():
        poses = load_cache(path)[2]
        mol = reference_for(path, states, poses.coords.shape[1])
        if mol is None:
            continue
        rmsd = pool_rmsds(ref, mol, poses.coords)
        if best is None or rmsd.min() < best[0].min():
            best = (rmsd, poses, mol)
    if best is None:
        return None
    rmsd, poses, mol = best
    order = np.argsort(poses.score)[:top]
    receptor_path = os.path.join(run_dir, PROTONATED_RECEPTOR_FILE)
    if not os.path.exists(receptor_path):
        receptor_path = prep.get("receptor") or cfg.receptor
    receptor = load_receptor(receptor_path, cfg.min_unit_atoms, cfg.require_metal, remove_waters=not cfg.keep_waters)
    center = np.array(prep["center"], float)
    mol_s = sanitized(mol)
    elements = [a.GetSymbol() for a in mol_s.GetAtoms()]
    extent = float(np.linalg.norm(poses.coords[0] - poses.coords[0].mean(0), axis=1).max())
    env = receptor.environment(center, cfg.search_radius + extent + cfg.env_margin)
    lig_types, env_types = score_types(receptor, env, mol_s, cfg)
    sub = poses.coords[order]
    strain = None
    if strain_on:
        try:
            e = pose_energies(mol_s, sub)
            strain = None if e is None or not np.isfinite(e).all() else e - e.min()
        except Exception:
            strain = None
    feats = pose_features(sub, elements, lig_types, receptor.coords[env], receptor.elements[env], env_types, center,
                          poses.score[order], strain)
    frame = pd.DataFrame(feats)
    frame.insert(0, "pool_index", order)
    frame.insert(0, "id", cid)
    frame["rmsd"] = rmsd[order]
    frame["n_rot"] = float(prep.get("n_rot") or 0)
    frame["metal"] = reference.get(cid, {}).get("metal", "")
    frame["logKd"] = pd.to_numeric(reference.get(cid, {}).get("logKd"), errors="coerce")
    frame["pool_best_rmsd"] = float(rmsd.min())
    return frame


def _work(task):
    cid, runs, crystal, reference, top, strain_on = task
    try:
        frame = complex_rows(cid, os.path.join(os.path.abspath(runs), cid), crystal, reference, top, strain_on)
        return cid, runs, frame, None
    except Exception as exc:
        return cid, runs, None, str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--reference", nargs="+", help="reference tables with metal/logKd; later files win. Default: "
                        "this folder's and ../gpdock/")
    parser.add_argument("--top", type=int, default=500, help="poses per complex taken from the pool by fast score")
    parser.add_argument("--no-strain", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (each needs about 1 GB)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    crystals = {cid: lig for cid, (_, lig) in find_complexes(args.data).items()}
    here = os.path.dirname(os.path.abspath(__file__))
    paths = args.reference or [os.path.join(here, "..", "gpdock", "reference_table.csv"),
                               os.path.join(here, "reference_table.csv")]
    reference = {}
    for path in paths:
        reference.update(load_table(path))
    ids = read_ids(args.ids)
    tasks = [(cid, runs, crystals.get(cid), reference, args.top, not args.no_strain) for runs in args.runs for cid in ids]
    frames = []
    if args.jobs > 1:
        import multiprocessing as mp
        results = mp.get_context("fork").Pool(args.jobs).imap(_work, tasks, chunksize=4)
    else:
        results = map(_work, tasks)
    for n, (cid, runs, frame, error) in enumerate(results, 1):
        name = os.path.basename(os.path.abspath(runs))
        if error:
            print("[%s %d/%d] %s error: %s" % (name, n, len(tasks), cid, error), flush=True)
        elif frame is None:
            print("[%s %d/%d] %s skipped" % (name, n, len(tasks), cid), flush=True)
        else:
            frame["run"] = name
            frames.append(frame)
            if n % 25 == 0 or args.jobs == 1:
                print("[%s %d/%d] %s %d poses, best rmsd %.2f" % (name, n, len(tasks), cid, len(frame),
                                                                  frame.rmsd.min()), flush=True)
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(args.out, index=False, float_format="%.5g")
    print("wrote %d poses, %d complexes -> %s" % (len(table), table.id.nunique(), args.out))


if __name__ == "__main__":
    main()
