"""Build an affinity label table from the PDBbind index files (and say what can be trained without any new docking).

  python aff_labels.py --pdbbind-index $GP/pdbbind/INDEX_general_PL_data.2020 $GP/pdbbind/INDEX_refined_data.2020 \\
      --exclude-ids ids_casf.txt ids_213.txt --cluster-file $GP/clusters-by-entity-30.txt --test-ids ids_casf.txt ids_213.txt \\
      --metal-from $GP/reference_table.csv reference_table.csv --docked-table learn_all_w.csv --out labels_pdbbind.csv

Index lines look like:  3zzf  2.20  2012  0.40  Ki=400mM  // 3zzf.pdf (NLG)
(code, resolution, year, -logKd/Ki, affinity string, reference). logKd = log10(affinity in M) = -pKd, the same
convention as reference_table.csv. Only '=' measurements of the chosen types are kept by default.
Writes <out> (id, metal, affinity_type, relation, affinity_M, logKd, resolution, year), ids_aff_overlap.txt
(labelled and already docked: trainable now) and ids_aff_new.txt (labelled, not docked yet).
"""
import argparse
import math
import os
import re

import numpy as np
import pandas as pd

UNITS = {"fM": 1e-15, "pM": 1e-12, "nM": 1e-9, "uM": 1e-6, "mM": 1e-3, "M": 1.0}
AFFINITY = re.compile(r"\b(Kd|Ki|IC50)\s*(<=|>=|=|<|>|~)\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(fM|pM|nM|uM|mM|M)\b")
METAL_SYMBOL = {"ZN": "Zn", "MG": "Mg", "MN": "Mn", "CA": "Ca", "FE": "Fe", "FE2": "Fe", "CU": "Cu", "CU1": "Cu",
                "CO": "Co", "NI": "Ni", "CD": "Cd"}
METALS = set(METAL_SYMBOL)
LIGAND = re.compile(r"\(([^()]*)\)\s*$")


def parse_index(path):
    rows, mismatch = [], 0
    with open(path, errors="replace") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            tok = line.split()
            if len(tok) < 5:
                continue
            m = AFFINITY.search(line)
            if not m:
                continue
            kind, rel, value, unit = m.groups()
            molar = float(value) * UNITS[unit]
            if molar <= 0:
                continue
            log_kd = math.log10(molar)
            try:
                if abs(-float(tok[3]) - log_kd) > 0.06:
                    mismatch += 1
            except ValueError:
                pass
            try:
                resolution = float(tok[1])
            except ValueError:
                resolution = np.nan
            name = LIGAND.search(line.strip())
            rows.append({"id": tok[0].lower(), "ligand": name.group(1).strip().upper() if name else "", "affinity_type": kind, "relation": rel, "affinity_M": molar,
                         "logKd": round(log_kd, 4), "resolution": resolution,
                         "year": int(tok[2]) if tok[2].isdigit() else np.nan})
    return rows, mismatch


def read_ids(paths):
    out = set()
    for p in paths:
        with open(p) as fh:
            out |= {l.strip().lower() for l in fh if l.strip()}
    return out


def cluster_map(path):
    cluster_of = {}
    with open(path) as fh:
        for k, line in enumerate(fh):
            for tok in line.split():
                cluster_of.setdefault(tok[:4].lower(), set()).add(k)
    return cluster_of


def metal_near_ligand(raw_dir, cid, ligand):
    """(nearest metal symbol, distance in A to the ligand's atoms) from a raw PDB; (None, nan) if unavailable."""
    path = os.path.join(raw_dir, cid + ".pdb")
    if not os.path.exists(path):
        return None, np.nan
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
            elif ligand and res == ligand and line[76:78].strip().upper() != "H":
                lig.append(xyz)
    if not metals or not lig:
        return None, np.nan
    m = np.array([x for _, x in metals])
    d = np.linalg.norm(m[:, None, :] - np.array(lig)[None, :, :], axis=-1).min(axis=1)
    k = int(np.argmin(d))
    return metals[k][0], float(d[k])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdbbind-index", nargs="+", required=True)
    parser.add_argument("--types", default="Kd,Ki", help="comma separated: Kd,Ki,IC50")
    parser.add_argument("--allow-relations", default="=", help="relations kept, e.g. '=' or '=,<,>'")
    parser.add_argument("--max-resolution", type=float, default=3.0)
    parser.add_argument("--exclude-ids", nargs="*", default=[])
    parser.add_argument("--cluster-file", help="clusters-by-entity-30.txt")
    parser.add_argument("--test-ids", nargs="*", default=[], help="ids whose 30%% clusters are removed from the labels")
    parser.add_argument("--metal-from", nargs="*", default=[], help="reference tables with a metal column")
    parser.add_argument("--docked-table", help="learn_*.csv of complexes already docked (for the overlap statistics)")
    parser.add_argument("--raw-dir", help="folder of raw PDB files (<id>.pdb): needed for --metal-only")
    parser.add_argument("--metal-only", action="store_true", help="keep complexes with a metal ion near the ligand")
    parser.add_argument("--metal-ligand-distance", type=float, default=6.0,
                        help="max distance (A) from a metal ion to any ligand atom for --metal-only (default 6)")
    parser.add_argument("--max-per-cluster", type=int, default=0, help="limit new ids per 30%% cluster (0 = no limit)")
    parser.add_argument("--max-new", type=int, default=0, help="limit the number of new ids (0 = no limit)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows, mismatch = [], 0
    for p in args.pdbbind_index:
        r, mm = parse_index(p)
        rows += r
        mismatch += mm
    table = pd.DataFrame(rows).drop_duplicates("id", keep="last")
    print("parsed %d entries with a numeric affinity (%d disagree with the -logKd column by more than 0.06)" % (
        len(table), mismatch))
    table = table[table.affinity_type.isin(args.types.split(","))]
    table = table[table.relation.isin(args.allow_relations.split(","))]
    table = table[~(table.resolution > args.max_resolution)]
    print("after type/relation/resolution filters: %d" % len(table))

    banned = read_ids(args.exclude_ids)
    n0 = len(table)
    table = table[~table.id.isin(banned)]
    print("removed %d ids listed in --exclude-ids" % (n0 - len(table)))
    cluster_of = cluster_map(args.cluster_file) if args.cluster_file else {}
    if cluster_of and args.test_ids:
        bad_clusters = set()
        for cid in read_ids(args.test_ids):
            bad_clusters |= cluster_of.get(cid, set())
        near = table.id.map(lambda c: bool(cluster_of.get(c, set()) & bad_clusters))
        print("removed %d ids sharing a 30%% sequence cluster with a test id" % int(near.sum()))
        table = table[~near]

    metal = {}
    for p in args.metal_from:
        ref = pd.read_csv(p, dtype={"id": str})
        metal.update({i.lower(): m for i, m in zip(ref["id"], ref["metal"]) if isinstance(m, str) and m})
    table["metal"] = table.id.map(metal).fillna("")
    if args.raw_dir:
        found = [metal_near_ligand(args.raw_dir, c, l) for c, l in zip(table.id, table.ligand)]
        table["pocket_metal"] = [f[0] or "" for f in found]
        table["metal_ligand_dist"] = [f[1] for f in found]
        no_pdb = sum(not os.path.exists(os.path.join(args.raw_dir, c + ".pdb")) for c in table.id)
        near = table["metal_ligand_dist"] <= args.metal_ligand_distance
        print("raw PDBs found for %d of %d ids; ligand with a metal within %.1f A: %d  %s" % (
            len(table) - no_pdb, len(table), args.metal_ligand_distance, int(near.sum()),
            table[near].pocket_metal.value_counts().to_dict()))
        print("  (ligand name not found in the PDB, e.g. peptides, or no metal ion in the file: %d)" % int(table.metal_ligand_dist.isna().sum()))
        blank = table["metal"] == ""
        table.loc[blank & near, "metal"] = table.loc[blank & near, "pocket_metal"]
        if args.metal_only:
            table = table[near | (table["metal"] != "") & table.id.isin(set(metal))]
    elif args.metal_only:
        raise SystemExit("--metal-only needs --raw-dir (download the raw PDBs first)")

    docked = set()
    if args.docked_table:
        docked = set(pd.read_csv(args.docked_table, usecols=["id"], dtype={"id": str})["id"].str.lower())
    overlap = table[table.id.isin(docked)]
    new = table[~table.id.isin(docked)]
    if args.max_per_cluster and cluster_of:
        key = new.id.map(lambda c: min(cluster_of.get(c, {hash(c)})))
        new = new.assign(_k=key).groupby("_k", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.max_per_cluster), random_state=args.seed)).drop(columns="_k")
    if args.max_new and len(new) > args.max_new:
        new = new.sample(args.max_new, random_state=args.seed)

    out = pd.concat([overlap, new]).sort_values("id")
    out["representative"] = 1
    cols = ["id", "representative", "metal", "affinity_type", "relation", "affinity_M", "logKd", "resolution", "year", "ligand"]
    if "metal_ligand_dist" in out:
        cols.append("metal_ligand_dist")
    out[cols].to_csv(args.out, index=False)
    base = os.path.splitext(args.out)[0]
    open("ids_aff_overlap.txt", "w").write("\n".join(overlap.id) + ("\n" if len(overlap) else ""))
    open("ids_aff_new.txt", "w").write("\n".join(new.id) + ("\n" if len(new) else ""))
    print("\nlabelled complexes: %d" % len(out))
    print("  already docked (trainable now, no new docking): %d  -> ids_aff_overlap.txt" % len(overlap))
    print("  not docked yet: %d  -> ids_aff_new.txt" % len(new))
    if len(overlap):
        print("  overlap by metal: %s" % overlap.metal.replace("", "unknown").value_counts().to_dict())
        print("  overlap logKd: mean %.2f, sd %.2f" % (overlap.logKd.mean(), overlap.logKd.std()))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
