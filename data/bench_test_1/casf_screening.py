"""CASF-2016 screening power with our docking: can the method tell the 5 true binders of a target from 280 other ligands?

  python casf_screening.py prepare --casf $CASF --work screening/final [--decoys 55]
  python casf_screening.py run --work screening/final --options dock_options.txt
  python casf_screening.py evaluate --work screening/final --score all

prepare builds, for each of the 57 targets, a library with its 5 true binders and the other ligands (all 280, or --decoys N
random ones) and the pocket centre (centroid of the target's crystal ligand). run docks every library with screen.py.
evaluate ranks each library by the final score and reports, as in CASF-2016, the success rate of finding the highest-affinity
binder in the top 1/5/10% and the enrichment factor, plus the mean ROC AUC.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from qmdock.chem.ligand import load_ligand

FRACTIONS = (0.01, 0.05, 0.10)
RDLogger.DisableLog("rdApp.*")


def read_targets(casf):
    targets = {}
    with open(os.path.join(casf, "power_screening", "TargetInfo.dat")) as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                tokens = line.split()
                targets[tokens[0].lower()] = [t.lower() for t in tokens[1:]]
    return targets


def read_affinity(path):
    affinity = {}
    with open(path) as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                tokens = line.split()
                affinity[tokens[0].lower()] = float(tokens[3])
    return affinity


def ligand_path(casf, cid):
    return os.path.join(casf, "coreset", cid, cid + "_ligand.sdf")


def read_sdf(path):
    mol = Chem.MolFromMolFile(path, removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError("cannot read " + path)
    return mol


def prepare(args):
    targets = read_targets(args.casf)
    ligands = sorted({c for binders in targets.values() for c in binders})
    rng = np.random.default_rng(args.seed)
    selected = sorted(targets)[:args.targets] if args.targets else sorted(targets)
    loaded = {}
    for target in selected:
        true = targets[target]
        pool = [c for c in ligands if c not in true]
        decoys = pool if not args.decoys else sorted(rng.choice(pool, size=min(args.decoys, len(pool)), replace=False))
        out = os.path.join(args.work, target)
        os.makedirs(out, exist_ok=True)
        writer = Chem.SDWriter(os.path.join(out, "library.sdf"))
        skipped = []
        for cid in list(true) + list(decoys):
            mol = loaded.get(cid)
            if mol is None and cid not in loaded:
                try:
                    mol = load_ligand(ligand_path(args.casf, cid))
                except Exception:
                    mol = None
                loaded[cid] = mol
            if mol is None:
                skipped.append(cid)
                continue
            mol = Chem.Mol(mol)
            mol.SetProp("_Name", cid)
            writer.write(mol)
        writer.close()
        decoys = [c for c in decoys if c not in skipped]
        crystal = read_sdf(ligand_path(args.casf, target))
        heavy = [a.GetIdx() for a in crystal.GetAtoms() if a.GetAtomicNum() > 1]
        center = crystal.GetConformer().GetPositions()[heavy].mean(axis=0)
        with open(os.path.join(out, "meta.json"), "w") as fh:
            json.dump({"target": target, "true": true, "n_ligands": len(true) + len(decoys), "skipped": skipped, "center": center.tolist(),
                       "protein": os.path.abspath(os.path.join(args.casf, "coreset", target, target + "_protein.pdb"))}, fh)
    unreadable = sorted(c for c, m in loaded.items() if m is None)
    print("prepared %d targets in %s; %d ligands could not be read and were left out: %s" % (len(selected), args.work, len(unreadable), unreadable[:10]))


def run(args):
    for target in sorted(d for d in os.listdir(args.work) if os.path.isfile(os.path.join(args.work, d, "meta.json"))):
        folder = os.path.abspath(os.path.join(args.work, target))
        with open(os.path.join(folder, "meta.json")) as fh:
            meta = json.load(fh)
        command = [sys.executable, os.path.join(ROOT, "screen.py"), "@" + os.path.abspath(args.options),
                   "--receptor", meta["protein"], "--ligands", os.path.join(folder, "library.sdf"),
                   "--center"] + ["%.3f" % c for c in meta["center"]] + [
                   "--out", os.path.join(folder, "out"), "--rank-by", "pkd", "--resume", "--search-radius", str(args.search_radius)]
        print(">>> " + target, flush=True)
        subprocess.run(command, cwd=ROOT, check=False)


def target_scores(folder, meta, score):
    table = pd.read_csv(os.path.join(folder, "out", "screening_results.csv"))
    values = {}
    for _, row in table.iterrows():
        if row.get("status") != "ok":
            continue
        if score == "pkd":
            value = row.get("pkd_pred")
        elif score == "energy":
            value = -row.get("e_final_kcal")
        else:
            value = row.get("heavy_atoms")
        if value is not None and np.isfinite(value):
            values[str(row["name"]).lower()] = float(value)
    return values


def auc(scores, true):
    positive = [scores[c] for c in true]
    negative = [v for c, v in scores.items() if c not in true]
    if not positive or not negative:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def evaluate_score(args, score, affinity):
    rows = []
    for target in sorted(d for d in os.listdir(args.work) if os.path.isfile(os.path.join(args.work, d, "meta.json"))):
        folder = os.path.join(args.work, target)
        with open(os.path.join(folder, "meta.json")) as fh:
            meta = json.load(fh)
        if not os.path.isfile(os.path.join(folder, "out", "screening_results.csv")):
            continue
        scored = target_scores(folder, meta, score)
        n = meta["n_ligands"]
        ordered = sorted(scored, key=lambda c: -scored[c])
        rank = {c: i + 1 for i, c in enumerate(ordered)}
        true = [c for c in meta["true"] if c in scored]
        best = max(meta["true"], key=lambda c: affinity.get(c, -math.inf))
        row = {"target": target, "n_ligands": n, "n_scored": len(scored), "true_scored": len(true), "auc": auc(scored, true)}
        for fraction in FRACTIONS:
            k = max(1, math.ceil(fraction * n))
            tag = "%g" % (fraction * 100)
            hits = sum(1 for c in meta["true"] if rank.get(c, n + 1) <= k)
            row["sr_%s" % tag] = float(rank.get(best, n + 1) <= k)
            row["ef_%s" % tag] = (hits / len(meta["true"])) / (k / n)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(args):
    affinity = read_affinity(args.coreset or os.path.join(args.casf, "power_scoring", "CoreSet.dat"))
    scores = ("pkd", "energy", "size") if args.score == "all" else (args.score,)
    summary = []
    for score in scores:
        table = evaluate_score(args, score, affinity)
        if table.empty:
            print("no finished targets for score %s" % score)
            continue
        table.to_csv(os.path.join(args.work, "screening_%s_per_target.csv" % score), index=False)
        line = {"score": score, "targets": len(table), "ligands_scored": "%d/%d" % (table.n_scored.sum(), table.n_ligands.sum()),
                "auc": table.auc.mean()}
        for fraction in FRACTIONS:
            tag = "%g" % (fraction * 100)
            line["SR_top%s%%" % tag] = 100 * table["sr_" + tag].mean()
            line["EF_%s%%" % tag] = table["ef_" + tag].mean()
        summary.append(line)
    result = pd.DataFrame(summary)
    pd.set_option("display.width", 200)
    print(result.round(2).to_string(index=False))
    result.to_csv(os.path.join(args.work, "screening_summary.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--casf", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--decoys", type=int, default=0)
    p.add_argument("--targets", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("run")
    p.add_argument("--work", required=True)
    p.add_argument("--options", required=True)
    p.add_argument("--search-radius", type=float, default=6.0)
    p = sub.add_parser("evaluate")
    p.add_argument("--work", required=True)
    p.add_argument("--casf", default=os.environ.get("CASF", ""))
    p.add_argument("--coreset")
    p.add_argument("--score", choices=("pkd", "energy", "size", "all"), default="all")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
