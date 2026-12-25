"""Interaction terms at the CRYSTAL pose (no docking), prepared with the same pipeline code as docking.

  python crystal_features.py --data $GP/split_dir_aff_w --ids ids_aff_all.txt --options $GP/dock_options_w.txt \\
      --work crystal_work/aff --jobs 4 --out crystal_aff.csv
One row per complex with exactly the per-pose terms of learn_table.py (steric, H-bond, hydrophobic, metal, electrostatics,
desolvation, burial, ...) at the experimental ligand pose. Receptor: the pipeline's own load_protonated (waters follow
the options file); ligand: load_ligand (with the sanitization repair) + describe_ligand, so charges, hydrogens and rotor
counts match what docking sees. The features are computed by qmdock.learn.affinity.pose_row, the same function that
scores docked poses, so training and docking features are identical.
"""
import argparse
import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd


def crystal_row(cid, protein, ligand, tokens, work):
    from qmdock.chem.hydrogens import load_protonated
    from qmdock.chem.ligand import load_ligand
    from qmdock.cli import build_parser, config_from_args
    from qmdock.learn.affinity import pose_row
    from qmdock.pipeline.ligandprep import describe_ligand

    out = os.path.join(work, cid)
    os.makedirs(out, exist_ok=True)
    args = build_parser("crystal").parse_args(["--receptor", protein, "--ligand", ligand, "--out", out] + tokens)
    cfg = config_from_args(args, args.ligand)
    mol = load_ligand(ligand)
    lig = describe_ligand(cfg, mol)
    receptor = load_protonated(cfg, out, lambda *a, **k: None)
    row = {"id": cid}
    row.update(pose_row(cfg, receptor, lig, mol.GetConformer().GetPositions()))
    return row


def _work(task):
    cid, protein, ligand, tokens, work = task
    try:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return cid, crystal_row(cid, protein, ligand, tokens, work), None
    except Exception as exc:
        return cid, None, "%s: %s" % (type(exc).__name__, exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with <id>_protein.pdb and <id>_ligand.sdf (split_dir style)")
    parser.add_argument("--ids", required=True)
    parser.add_argument("--options", required=True, help="the docking options file (waters, radii, chemistry settings)")
    parser.add_argument("--work", default="crystal_work", help="where protonated receptors are written (reused on restart)")
    parser.add_argument("--reference", nargs="+", help="tables with metal/logKd to attach (later files win)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from bench_common import find_complexes, load_table, read_ids, read_options
    tokens = read_options(path=args.options)
    found = find_complexes(args.data)
    ids = [i for i in read_ids(args.ids) if i in found]
    missing = len(read_ids(args.ids)) - len(ids)
    if args.limit:
        ids = ids[:args.limit]
    print("%d complexes to process (%d ids have no protein/ligand file in --data)" % (len(ids), missing), flush=True)
    tasks = [(cid, found[cid][0], found[cid][1], tokens, os.path.abspath(args.work)) for cid in ids]
    if args.jobs > 1:
        import multiprocessing as mp
        results = mp.get_context("fork").Pool(args.jobs).imap(_work, tasks, chunksize=2)
    else:
        results = map(_work, tasks)
    rows, failed = [], {}
    for n, (cid, row, error) in enumerate(results, 1):
        if row is None:
            failed[cid] = error
            print("[%d/%d] %s failed: %s" % (n, len(tasks), cid, error), flush=True)
            continue
        rows.append(row)
        if n % 50 == 0:
            print("%d/%d done" % (n, len(tasks)), flush=True)
    table = pd.DataFrame(rows)
    here = os.path.dirname(os.path.abspath(__file__))
    paths = args.reference or [os.path.join(here, "..", "gpdock", "reference_table.csv"), os.path.join(here, "reference_table.csv")]
    reference = {}
    for p in paths:
        reference.update(load_table(p))
    table["metal"] = [reference.get(i, {}).get("metal", "") for i in table["id"]]
    table["logKd"] = [pd.to_numeric(reference.get(i, {}).get("logKd"), errors="coerce") for i in table["id"]]
    table.to_csv(args.out, index=False, float_format="%.5g")
    print("wrote %d complexes (%d failed) -> %s" % (len(table), len(failed), args.out))
    if failed:
        kinds = pd.Series([e.split(":")[0] for e in failed.values()]).value_counts().to_dict()
        print("failure types: %s" % kinds)


if __name__ == "__main__":
    main()
