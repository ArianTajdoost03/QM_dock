"""Dock a complex set with AutoDock Vina, AutoDock4 or PLANTS and write rmsd_results.csv in the format of collect_rmsd.py.

  python baseline_dock.py --program vina --data split_dir --ids ids_213.txt --out runs/vina_213 --jobs 4
  python baseline_dock.py --program ad4 --data split_dir --ids ids_213.txt --out runs/ad4_213 --jobs 4
  python baseline_dock.py --program plants --plants-bin /path/to/PLANTS --data split_dir --ids ids_213.txt --out runs/plants_213

Every program gets the same input: <id>_protein.pdb (no waters) and a random ETKDG conformer of <id>_ligand.sdf (never the
crystal conformer), a box or sphere centred on the crystal ligand, and the top-ranked pose is compared with the crystal pose.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from bench_common import find_complexes, load_table, read_ids
from collect_rmsd import TOP_N
from rmsd import best_rmsd, load_mols

RDLogger.DisableLog("rdApp.*")
METAL_CHARGE = {"ZN": 2.0, "MG": 2.0, "CA": 2.0, "MN": 2.0, "FE": 2.0, "CU": 2.0, "CO": 2.0, "NI": 2.0, "CD": 2.0}
AD4_TYPES = ("A", "C", "N", "NA", "OA", "SA", "HD", "F", "Cl", "Br", "I", "P", "S", "Zn", "Mg", "Mn", "Ca", "Fe")


def crystal_ligand(path):
    mol = load_mols(path)[0]
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    xyz = mol.GetConformer().GetPositions()[heavy]
    return mol, xyz.mean(axis=0)


def random_conformer(path, seed):
    mol = Chem.MolFromMolFile(path, removeHs=False, sanitize=True)
    if mol is None:
        raise ValueError("ligand cannot be sanitized")
    mol = Chem.AddHs(mol, addCoords=True)
    if AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) != 0:
        raise ValueError("conformer embedding failed")
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass
    return mol


def obabel(args, out):
    subprocess.run(["obabel"] + args + ["-O", out], check=True, capture_output=True)


def fix_metal_charges(pdbqt):
    lines = []
    for line in open(pdbqt):
        if line.startswith(("ATOM", "HETATM")):
            element = line[12:16].strip().upper()[:2]
            if element in METAL_CHARGE:
                line = line[:70] + "%6.3f" % METAL_CHARGE[element] + line[76:]
        lines.append(line)
    with open(pdbqt, "w") as fh:
        fh.writelines(lines)


def ligand_pdbqt(mol):
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    setup = MoleculePreparation().prepare(mol)[0]
    text, ok, error = PDBQTWriterLegacy.write_string(setup)
    if not ok:
        raise ValueError("meeko: " + error)
    return text


def poses_from_pdbqt(text):
    from meeko import PDBQTMolecule, RDKitMolCreate
    parsed = PDBQTMolecule(text, is_dlg=False, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(parsed)
    if not mols or mols[0] is None:
        raise ValueError("no poses could be read back")
    mol = mols[0]
    return [Chem.Mol(mol, confId=c.GetId()) for c in mol.GetConformers()]


def run_vina(protein, mol, center, work, args, seed):
    from vina import Vina
    receptor = os.path.join(work, "receptor.pdbqt")
    obabel(["-ipdb", protein, "-xr", "-p", "7.4"], receptor)
    fix_metal_charges(receptor)
    engine = Vina(sf_name="vina", cpu=args.cpu, seed=seed, verbosity=0)
    engine.set_receptor(rigid_pdbqt_filename=receptor)
    engine.set_ligand_from_string(ligand_pdbqt(mol))
    engine.compute_vina_maps(center=list(map(float, center)), box_size=[args.box] * 3)
    engine.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)
    scores = [float(e[0]) for e in engine.energies(n_poses=args.n_poses)]
    return poses_from_pdbqt(engine.poses(n_poses=args.n_poses)), scores


def write_gpf(path, receptor_name, receptor_types, ligand_types, center, box):
    npts = int(round(box / 0.375))
    npts += npts % 2
    lines = ["npts %d %d %d" % (npts, npts, npts), "gridfld %s.maps.fld" % receptor_name, "spacing 0.375",
             "receptor_types " + " ".join(receptor_types), "ligand_types " + " ".join(ligand_types),
             "receptor %s.pdbqt" % receptor_name, "gridcenter %.3f %.3f %.3f" % tuple(center),
             "smooth 0.5"]
    lines += ["map %s.%s.map" % (receptor_name, t) for t in ligand_types]
    lines += ["elecmap %s.e.map" % receptor_name, "dsolvmap %s.d.map" % receptor_name, "dielectric -0.1465"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def pdbqt_types(text):
    return sorted({line[77:79].strip() for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))})


def run_ad4(protein, mol, center, work, args, seed):
    from vina import Vina
    name = "receptor"
    receptor = os.path.join(work, name + ".pdbqt")
    obabel(["-ipdb", protein, "-xr", "-p", "7.4"], receptor)
    fix_metal_charges(receptor)
    ligand = ligand_pdbqt(mol)
    types = [t for t in pdbqt_types(ligand) if t]
    write_gpf(os.path.join(work, name + ".gpf"), name, pdbqt_types(open(receptor).read()), types, center, args.box)
    subprocess.run([args.autogrid, "-p", name + ".gpf", "-l", name + ".glg"], cwd=work, check=True, capture_output=True)
    engine = Vina(sf_name="ad4", cpu=args.cpu, seed=seed, verbosity=0)
    engine.load_maps(map_prefix_filename=os.path.join(work, name))
    engine.set_ligand_from_string(ligand)
    engine.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)
    scores = [float(e[0]) for e in engine.energies(n_poses=args.n_poses)]
    return poses_from_pdbqt(engine.poses(n_poses=args.n_poses)), scores


def run_plants(protein, mol, center, work, args, seed):
    protein_mol2 = os.path.join(work, "protein.mol2")
    ligand_mol2 = os.path.join(work, "ligand.mol2")
    obabel(["-ipdb", protein, "-p", "7.4"], protein_mol2)
    sdf = os.path.join(work, "ligand_start.sdf")
    writer = Chem.SDWriter(sdf)
    writer.write(mol)
    writer.close()
    obabel(["-isdf", sdf], ligand_mol2)
    config = ["scoring_function chemplp", "search_speed speed1", "protein_file protein.mol2", "ligand_file ligand.mol2",
              "output_dir out", "write_multi_mol2 1", "bindingsite_center %.3f %.3f %.3f" % tuple(center),
              "bindingsite_radius %.1f" % (args.box / 2), "cluster_structures %d" % args.n_poses, "cluster_rmsd 1.0",
              "write_ranking_links 0", "write_protein_bindingsite 0", "write_protein_conformations 0",
              "write_protein_splitted 0"]
    with open(os.path.join(work, "plants.config"), "w") as fh:
        fh.write("\n".join(config) + "\n")
    subprocess.run([args.plants_bin, "--mode", "screen", "plants.config"], cwd=work, check=True, capture_output=True)
    ranking = pd.read_csv(os.path.join(work, "out", "ranking.csv"))
    ranking = ranking.sort_values("SCORE").reset_index(drop=True)
    text = open(os.path.join(work, "out", "docked_ligands.mol2")).read()
    blocks = ["@<TRIPOS>MOLECULE" + b for b in text.split("@<TRIPOS>MOLECULE") if b.strip()]
    by_name = {}
    for block in blocks:
        mol_i = Chem.MolFromMol2Block(block, sanitize=False, removeHs=False)
        if mol_i is not None:
            by_name[block.splitlines()[1].strip()] = mol_i
    poses, scores = [], []
    for _, row in ranking.iterrows():
        entry = str(row["LIGAND_ENTRY"]).strip()
        if entry in by_name:
            poses.append(by_name[entry])
            scores.append(float(row["SCORE"]))
    if not poses:
        raise ValueError("PLANTS wrote no readable poses")
    return poses, scores


RUNNERS = {"vina": run_vina, "ad4": run_ad4, "plants": run_plants}


def dock_one(task):
    cid, protein, ligand, args = task
    row = {"id": cid, "status": "failed"}
    start = time.time()
    work = tempfile.mkdtemp(prefix="%s_%s_" % (args.program, cid))
    try:
        ref, center = crystal_ligand(ligand)
        row["n_heavy"] = sum(1 for a in ref.GetAtoms() if a.GetAtomicNum() > 1)
        mol = random_conformer(ligand, args.seed)
        row["n_rot"] = Chem.rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(mol))
        poses, scores = RUNNERS[args.program](protein, mol, center, work, args, args.seed)
        rmsds = [best_rmsd(ref, p)[0] for p in poses]
        row.update(status="ok", n_poses=len(poses), top1_rmsd=rmsds[0], top1_e_final=scores[0], best_pose_rmsd=min(rmsds))
        for n in TOP_N:
            row["rmsd_top%d_min" % n] = min(rmsds[:n])
    except Exception as exc:
        row["error"] = str(exc)[:200]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    row["seconds"] = round(time.time() - start, 1)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--program", choices=sorted(RUNNERS), required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reference", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_table.csv"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--box", type=float, default=20.0)
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--n-poses", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--plants-bin", default="PLANTS")
    parser.add_argument("--autogrid", default="autogrid4")
    args = parser.parse_args()

    complexes = find_complexes(args.data)
    ids = [i for i in read_ids(args.ids) if i in complexes]
    if args.limit:
        ids = ids[:args.limit]
    reference = load_table(args.reference)
    store = os.path.join(args.out, "results")
    os.makedirs(store, exist_ok=True)

    def stored(cid):
        path = os.path.join(store, cid + ".json")
        if not os.path.isfile(path) or args.force:
            return None
        with open(path) as fh:
            row = json.load(fh)
        return None if row.get("status") != "ok" and args.retry_failed else row

    done = {cid: stored(cid) for cid in ids}
    pending = [cid for cid in ids if done[cid] is None]
    print("%d complexes, %d already finished, %d to dock" % (len(ids), len(ids) - len(pending), len(pending)), flush=True)

    def finish(row):
        info = reference.get(row["id"], {})
        row["metal"] = info.get("metal", "")
        try:
            row["logKd"] = float(info["logKd"])
        except (KeyError, ValueError):
            row["logKd"] = math.nan
        with open(os.path.join(store, row["id"] + ".json"), "w") as fh:
            json.dump(row, fh)
        done[row["id"]] = row

    def write_table():
        rows = [done[cid] if done[cid] is not None else {"id": cid, "status": "not_run"} for cid in ids]
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "rmsd_results.csv"), index=False)
        return pd.DataFrame(rows)

    tasks = [(cid, complexes[cid][0], complexes[cid][1], args) for cid in pending]
    with cf.ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(dock_one, task) for task in tasks]
        for k, future in enumerate(cf.as_completed(futures), 1):
            row = future.result()
            finish(row)
            print("[%d/%d] %s %s (%.0f s)%s" % (k, len(tasks), row["id"], row["status"], row["seconds"],
                                              " " + row.get("error", "") if row["status"] != "ok" else ""), flush=True)
            if k % 10 == 0:
                write_table()
    table = write_table()
    ok = table[table.status == "ok"]
    print("complexes: %d, scored: %d" % (len(table), len(ok)))
    if len(ok):
        print("top-1 success (<=2 A): %.1f%% of all" % (100.0 * (ok.top1_rmsd <= 2.0).sum() / len(table)))
        print("best-pose success (<=2 A): %.1f%% of all" % (100.0 * (ok.best_pose_rmsd <= 2.0).sum() / len(table)))
    print("wrote " + os.path.join(args.out, "rmsd_results.csv"))


if __name__ == "__main__":
    main()
