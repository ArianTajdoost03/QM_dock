"""Held-out PDBbind complexes that NO model has seen: a metal-bound set and a non-metal set, with labels.

Two stages (you download the raw PDBs between them):
  python make_heldout.py --stage candidates --pdbbind-index $GP/pdbbind/index/INDEX_general_PL.2020R1.lst \\
      --exclude-ids ids_casf.txt ids_213.txt $GP/ids_trainval_clean.txt --train-labels labels_pdbbind.csv labels_biolip.csv \\
      --independent-of $GP/ids_trainval_clean.txt --cluster-file $GP/clusters-by-entity-30.txt --n 1500 --out-prefix heldout
  (download heldout_candidates.txt into a raw PDB folder, then)
  python make_heldout.py --stage split --pdbbind-index ... (same exclusions) --raw-dir $GP/raw_pdbs_heldout \\
      --n-metal 150 --n-nonmetal 150 --out-prefix heldout
Never used: ids in --exclude-ids (test sets and every id the pose models trained on), ids whose labels trained the affinity
models (--train-labels), and ids sharing a 30% sequence cluster with --independent-of (the training ids), so these sets
are independent of all training data. Only '=' Kd/Ki values with resolution <= --max-resolution are used.
Metal set: a metal ion within --metal-distance A of the ligand named in the index. Non-metal set: no metal ion within
--clean-distance A. Ambiguous cases are left out.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from aff_labels import METAL_SYMBOL, METALS, cluster_map, parse_index, read_ids


def classify(raw_dir, cid, ligand, metal_distance, clean_distance):
    """('metal', symbol) / ('nonmetal', '') / ('unknown', '') from a raw PDB and the ligand code of the index."""
    path = os.path.join(raw_dir, cid + ".pdb")
    if not os.path.exists(path) or not ligand:
        return "unknown", ""
    metals, lig = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("HETATM"):
                continue
            res = line[17:20].strip().upper()
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            if res in METALS:
                metals.append((METAL_SYMBOL[res], xyz))
            elif res == ligand and line[76:78].strip().upper() != "H":
                lig.append(xyz)
    if not lig:
        return "unknown", ""
    if not metals:
        return "nonmetal", ""
    m, l = np.array([x for _, x in metals]), np.array(lig)
    d = np.linalg.norm(m[:, None, :] - l[None, :, :], axis=-1).min(axis=1)
    k = int(np.argmin(d))
    if d[k] <= metal_distance:
        return "metal", metals[k][0]
    return ("nonmetal", "") if d[k] > clean_distance else ("unknown", "")


def pick(frame, n, cluster_of, per_cluster, rng):
    if len(frame) == 0:
        return frame
    key = frame["id"].map(lambda c: min(cluster_of.get(c, {hash(c) % 10 ** 9 + 10 ** 7})))
    frame = frame.assign(_k=key).sample(frac=1.0, random_state=int(rng.integers(0, 10 ** 6)))
    frame = frame.groupby("_k", group_keys=False).head(per_cluster) if per_cluster else frame
    return frame.head(n).drop(columns="_k")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("candidates", "split"), required=True)
    parser.add_argument("--pdbbind-index", nargs="+", required=True)
    parser.add_argument("--exclude-ids", nargs="*", default=[])
    parser.add_argument("--train-labels", nargs="*", default=[])
    parser.add_argument("--independent-of", nargs="*", default=[])
    parser.add_argument("--cluster-file")
    parser.add_argument("--max-resolution", type=float, default=3.0)
    parser.add_argument("--n", type=int, default=1500, help="candidates to download (stage candidates)")
    parser.add_argument("--raw-dir")
    parser.add_argument("--n-metal", type=int, default=150)
    parser.add_argument("--n-nonmetal", type=int, default=150)
    parser.add_argument("--metal-distance", type=float, default=6.0)
    parser.add_argument("--clean-distance", type=float, default=12.0)
    parser.add_argument("--max-per-cluster", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-prefix", default="heldout")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for p in args.pdbbind_index:
        rows += parse_index(p)[0]
    table = pd.DataFrame(rows).drop_duplicates("id", keep="last")
    table = table[table.affinity_type.isin(["Kd", "Ki"]) & (table.relation == "=") & ~(table.resolution > args.max_resolution)]
    print("PDBbind entries with a Kd/Ki '=' value: %d" % len(table))
    banned = read_ids(args.exclude_ids)
    for p in args.train_labels:
        banned |= {i.lower() for i in pd.read_csv(p, dtype={"id": str})["id"]}
    table = table[~table.id.isin(banned)]
    print("after removing excluded / training ids: %d" % len(table))
    cluster_of = cluster_map(args.cluster_file) if args.cluster_file else {}
    if cluster_of and args.independent_of:
        bad = set()
        for cid in read_ids(args.independent_of):
            bad |= cluster_of.get(cid, set())
        near = table.id.map(lambda c: bool(cluster_of.get(c, set()) & bad))
        print("removed %d sharing a 30%% cluster with the training ids" % int(near.sum()))
        table = table[~near]
    prefix = args.out_prefix
    if args.stage == "candidates":
        chosen = pick(table, args.n, cluster_of, args.max_per_cluster, rng)
        with open(prefix + "_candidates.txt", "w") as fh:
            fh.write("\n".join(chosen.id) + "\n")
        chosen.to_csv(prefix + "_candidates_labels.csv", index=False)
        print("wrote %d candidates -> %s_candidates.txt (download their raw PDBs, then run --stage split)" % (len(chosen), prefix))
        return
    if not args.raw_dir:
        raise SystemExit("--raw-dir is required for --stage split")
    cands = [i.lower() for i in open(prefix + "_candidates.txt").read().split()]
    table = table[table.id.isin(cands)].copy()
    kinds = [classify(args.raw_dir, r.id, r.ligand, args.metal_distance, args.clean_distance) for r in table.itertuples()]
    table["class"] = [k[0] for k in kinds]
    table["metal"] = [k[1] for k in kinds]
    print("classified: %s" % table["class"].value_counts().to_dict())
    metal = pick(table[table["class"] == "metal"], args.n_metal, cluster_of, args.max_per_cluster, rng)
    clean = pick(table[table["class"] == "nonmetal"], args.n_nonmetal, cluster_of, args.max_per_cluster, rng)
    for name, frame in (("metal", metal), ("nonmetal", clean)):
        with open("ids_%s_%s.txt" % (prefix, name), "w") as fh:
            fh.write("\n".join(frame.id) + ("\n" if len(frame) else ""))
    both = pd.concat([metal, clean])
    both["representative"] = 1
    both[["id", "representative", "metal", "affinity_type", "relation", "affinity_M", "logKd", "resolution", "year", "ligand", "class"]].to_csv(
        "labels_%s.csv" % prefix, index=False)
    print("metal set: %d (by metal %s) | non-metal set: %d" % (len(metal), metal.metal.value_counts().to_dict(), len(clean)))
    print("pKd: metal mean %.2f sd %.2f | non-metal mean %.2f sd %.2f" % (-metal.logKd.mean(), metal.logKd.std(), -clean.logKd.mean(), clean.logKd.std()))
    print("wrote ids_%s_metal.txt, ids_%s_nonmetal.txt, labels_%s.csv" % (prefix, prefix, prefix))


if __name__ == "__main__":
    main()
