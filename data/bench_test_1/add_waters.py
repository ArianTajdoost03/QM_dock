import argparse
import glob
import gzip
import os
import shutil

import numpy as np
from rdkit import Chem

from bench_common import find_complexes, read_ids
from qmdock.chem.elements import METALS, WATER_NAMES

MIN_LIGAND_DISTANCE = 2.2


def raw_path(raw_dir, cid):
    for name in (cid, cid.upper(), cid.lower(), "pdb" + cid):
        for ext in (".pdb", ".ent", ".PDB", ".pdb.gz", ".ent.gz"):
            path = os.path.join(raw_dir, name + ext)
            if os.path.exists(path):
                return path
    found = []
    for path in glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True):
        base = os.path.basename(path).lower()
        if os.path.isfile(path) and cid.lower() in base and base.endswith((".pdb", ".ent", ".pdb.gz", ".ent.gz")) \
                and "_ligand" not in base and "_protein" not in base:
            found.append(path)
    return min(found, key=lambda p: len(os.path.basename(p))) if found else None


def open_text(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def raw_waters(path, min_occupancy, max_bfactor):
    out, first_alt = [], {}
    with open_text(path) as handle:
        for line in handle:
            if not line.startswith("HETATM") or len(line.rstrip("\r\n")) < 54:
                continue
            if line[17:20].strip() not in WATER_NAMES:
                continue
            if line[12:16].strip() not in ("O", "OW", "OH2", "O1"):
                continue
            alt = line[16].strip()
            slot = (line[21], line[22:27])
            if alt and first_alt.setdefault(slot, alt) != alt:
                continue
            try:
                occupancy = float(line[54:60])
            except ValueError:
                occupancy = 1.0
            try:
                bfactor = float(line[60:66])
            except ValueError:
                bfactor = 0.0
            if occupancy < min_occupancy or (max_bfactor and bfactor > max_bfactor):
                continue
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            text = line[:16] + " " + line[17:76].rstrip("\r\n").ljust(60)[:59]
            out.append((np.array(xyz), text[:76].ljust(76) + " O  "))
    return out


def protein_metals(path):
    found = []
    with open(path) as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
                element = line[76:78].strip().capitalize() if len(line) >= 78 else ""
                if element in METALS:
                    found.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return np.array(found)


def ligand_xyz(path):
    mol = Chem.MolFromMolFile(path, removeHs=False)
    if mol is None:
        suppl = Chem.SDMolSupplier(path, removeHs=False, sanitize=False)
        mol = next(iter(suppl))
    xyz = mol.GetConformer().GetPositions()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return xyz[heavy]


def choose(waters, ligand, metals, mode, radius, metal_radius, min_distance=MIN_LIGAND_DISTANCE):
    keep = []
    for xyz, line in waters:
        near_lig = np.linalg.norm(ligand - xyz, axis=1).min()
        if near_lig < min_distance:
            continue
        if mode == "pocket":
            if near_lig <= radius:
                keep.append(line)
        else:
            if len(metals) and np.linalg.norm(metals - xyz, axis=1).min() <= metal_radius:
                keep.append(line)
    return keep


def main():
    parser = argparse.ArgumentParser(description="Copy a split data folder and add the crystal waters from the raw PDB files")
    parser.add_argument("--data", default="split_dir")
    parser.add_argument("--raw", default="raw_pdbs")
    parser.add_argument("--out", default="split_dir_w")
    parser.add_argument("--ids")
    parser.add_argument("--mode", choices=("pocket", "metal"), default="pocket")
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--metal-radius", type=float, default=3.2)
    parser.add_argument("--min-occupancy", type=float, default=0.5)
    parser.add_argument("--max-bfactor", type=float, default=0.0)
    parser.add_argument("--min-ligand-distance", type=float, default=MIN_LIGAND_DISTANCE)
    args = parser.parse_args()
    complexes = find_complexes(args.data)
    ids = read_ids(args.ids) if args.ids else sorted(complexes)
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.data):
        path = os.path.join(args.data, name)
        if os.path.isfile(path):
            shutil.copy(path, os.path.join(args.out, name))
    totals, missing = [], []
    for cid in ids:
        if cid not in complexes:
            continue
        protein, ligand = complexes[cid]
        raw = raw_path(args.raw, cid)
        if raw is None:
            missing.append(cid)
            continue
        folder = os.path.join(args.out, cid)
        os.makedirs(folder, exist_ok=True)
        shutil.copy(ligand, os.path.join(folder, os.path.basename(ligand)))
        with open(protein) as handle:
            lines = [l for l in handle if not l.startswith(("END", "ENDMDL"))]
        kept = choose(raw_waters(raw, args.min_occupancy, args.max_bfactor), ligand_xyz(ligand), protein_metals(protein),
                      args.mode, args.radius, args.metal_radius, args.min_ligand_distance)
        with open(os.path.join(folder, os.path.basename(protein)), "w") as handle:
            handle.writelines(lines)
            handle.writelines(l.rstrip() + "\n" for l in kept)
            handle.write("END\n")
        totals.append(len(kept))
    print("%d complexes written to %s, waters per complex: median %s, min %s, max %s, none for %d" % (
        len(totals), args.out, int(np.median(totals)) if totals else 0, min(totals) if totals else 0,
        max(totals) if totals else 0, sum(1 for t in totals if t == 0)))
    if missing:
        print("no raw PDB file found for %d ids (first few: %s) under %s" % (len(missing), ", ".join(missing[:8]), os.path.abspath(args.raw)))
        print("folder exists: %s, files in it: %d" % (os.path.isdir(args.raw), len(glob.glob(os.path.join(args.raw, "**", "*"), recursive=True))))


if __name__ == "__main__":
    main()
