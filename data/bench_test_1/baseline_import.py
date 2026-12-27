"""Score poses from a program that cannot be scripted here (Glide, GOLD, LeDock, ...) in the same table as the other runs.

  python baseline_import.py --poses-dir glide_poses --data split_dir --ids ids_213.txt --out runs/glide_213 [--score-prop r_i_docking_score]

glide_poses/<id>.sdf holds the poses of one complex, best-ranked first; the optional property is the program's score
(lower = stronger binding, as in kcal/mol; negate it first if your program reports higher = better).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from bench_common import find_complexes, load_table, read_ids
from collect_rmsd import TOP_N
from rmsd import best_rmsd, load_mols


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poses-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--score-prop")
    parser.add_argument("--reference", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_table.csv"))
    args = parser.parse_args()
    complexes = find_complexes(args.data)
    reference = load_table(args.reference)
    rows = []
    for cid in read_ids(args.ids):
        info = reference.get(cid, {})
        row = {"id": cid, "metal": info.get("metal", ""), "status": "not_run"}
        try:
            row["logKd"] = float(info["logKd"])
        except (KeyError, ValueError):
            row["logKd"] = math.nan
        path = os.path.join(args.poses_dir, cid + ".sdf")
        if cid in complexes and os.path.isfile(path):
            try:
                ref = load_mols(complexes[cid][1])[0]
                poses = load_mols(path)
                rmsds = [best_rmsd(ref, p)[0] for p in poses]
                row.update(status="ok", n_poses=len(poses), top1_rmsd=rmsds[0], best_pose_rmsd=min(rmsds),
                           n_heavy=sum(1 for a in ref.GetAtoms() if a.GetAtomicNum() > 1))
                for n in TOP_N:
                    row["rmsd_top%d_min" % n] = min(rmsds[:n])
                if args.score_prop and poses[0].HasProp(args.score_prop):
                    row["top1_e_final"] = float(poses[0].GetProp(args.score_prop))
            except Exception as exc:
                row.update(status="failed", error=str(exc)[:200])
        rows.append(row)
    os.makedirs(args.out, exist_ok=True)
    table = pd.DataFrame(rows)
    path = os.path.join(args.out, "rmsd_results.csv")
    table.to_csv(path, index=False)
    ok = table[table.status == "ok"]
    print("complexes: %d, scored: %d" % (len(table), len(ok)))
    if len(ok):
        print("top-1 success (<=2 A): %.1f%% of all" % (100.0 * (ok.top1_rmsd <= 2.0).sum() / len(table)))
    print("wrote " + path)


if __name__ == "__main__":
    main()
