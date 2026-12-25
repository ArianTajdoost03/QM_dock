"""Affinity labels for OUR complexes from BioLiP (manual survey, Binding MOAD, BindingDB; PDBbind values if present).

  python biolip_labels.py --biolip $BIOLIP --peek                       # look at the affinity columns first
  python biolip_labels.py --biolip $BIOLIP --data $GP/split_dir_w_all --ids $GP/ids_trainval_clean.txt \\
      --metal-from $GP/reference_table.csv --out labels_biolip.csv
BioLiP is tab separated: col 1 PDB id, col 5 ligand code (CCD), cols 14-17 binding affinity strings (manual survey,
Binding MOAD, PDBbind-CN, BindingDB). The ligand of each of our complexes is read from the title of <id>_ligand.sdf
(written by split_complexes.py as <id>_<CCD>), so a label is only used when it belongs to the ligand we dock.
Per complex the first source with a value wins (order --sources); several values are reduced to their median and
dropped if they disagree by more than --max-spread log units. Only '=' Kd/Ki values are used by default.
Output matches the other label files (id, logKd = log10(M), ...).
"""
import argparse
import gzip
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from aff_labels import AFFINITY, UNITS

SOURCE_COL = {"manual": 13, "moad": 14, "pdbbind": 15, "bindingdb": 16}      # 0-based columns of the tab-separated file


def open_text(path):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")


ASSOC = re.compile(r"\b(Ka|Kb)\s*(<=|>=|=|<|>|~)\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)(?:\s*\+-\s*[0-9.eE+-]+)?\s*(fM|pM|nM|uM|mM|M)\^-1")


def parse_affinities(text, types, relations):
    """All (type, relation, molar) found in one affinity cell. Association constants (Ka=8900M^-1) become Kd = 1/Ka
    and count as Kd when Kd is among the wanted types."""
    out = []
    text = text.replace("\u00b5", "u").replace("\u03bc", "u")
    for kind, rel, value, unit in AFFINITY.findall(text):
        if kind in types and rel in relations:
            molar = float(value) * UNITS[unit]
            if molar > 0:
                out.append((kind, rel, molar))
    if "Kd" in types:
        for kind, rel, value, unit in ASSOC.findall(text):
            flipped = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}.get(rel, rel)       # a large Ka is a small Kd
            if flipped in relations and float(value) > 0:
                out.append(("Kd", flipped, UNITS[unit] / float(value)))
    return out


def ligand_files(data_dir):
    """{id: path} of every <id>_ligand.sdf under data_dir, whatever the folder layout."""
    found = {}
    for root, _, files in os.walk(data_dir):
        for name in files:
            if name.endswith("_ligand.sdf"):
                found[name[:-len("_ligand.sdf")].lower()] = os.path.join(root, name)
    return found


def ligand_code(path):
    """CCD code of the ligand we dock, from the SDF title '<id>_<CCD>' (written by split_complexes.py)."""
    with open(path, errors="replace") as fh:
        title = fh.readline().strip()
    return title.split("_", 1)[1].upper() if "_" in title else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--biolip", required=True, help="BioLiP.txt or BioLiP.txt.gz")
    parser.add_argument("--peek", action="store_true", help="print examples of each affinity column and stop")
    parser.add_argument("--data", help="split folder with <id>/<id>_ligand.sdf (e.g. $GP/split_dir_w_all)")
    parser.add_argument("--ids")
    parser.add_argument("--metal-from", nargs="*", default=[])
    parser.add_argument("--types", default="Kd,Ki")
    parser.add_argument("--allow-relations", default="=")
    parser.add_argument("--sources", default="manual,moad,pdbbind,bindingdb")
    parser.add_argument("--max-spread", type=float, default=1.0)
    parser.add_argument("--out")
    args = parser.parse_args()

    if args.peek:
        seen = {k: [] for k in SOURCE_COL}
        counts = {k: 0 for k in SOURCE_COL}
        ok = {k: 0 for k in SOURCE_COL}
        rows = 0
        with open_text(args.biolip) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                rows += 1
                for name, col in SOURCE_COL.items():
                    if len(f) > col and f[col].strip():
                        counts[name] += 1
                        ok[name] += bool(parse_affinities(f[col], {"Kd", "Ki"}, {"="}))
                        if len(seen[name]) < 8:
                            seen[name].append(f[col].strip())
        print("rows: %d (columns in the first rows: %d)" % (rows, len(f)))
        for name in SOURCE_COL:
            print("\n%-9s column %d: %d non-empty, %d with a parsable Kd/Ki '='" % (name, SOURCE_COL[name] + 1, counts[name], ok[name]))
            for s in seen[name]:
                print("    %r" % s)
        return

    if not (args.data and args.ids and args.out):
        raise SystemExit("--data, --ids and --out are required (or use --peek)")
    ids = [l.strip().lower() for l in open(args.ids) if l.strip()]
    wanted = {}
    files = ligand_files(args.data)
    for cid in ids:
        code = ligand_code(files[cid]) if cid in files else ""
        if code:
            wanted[(cid, code)] = []
    print("complexes: %d, with a ligand code: %d" % (len(ids), len(wanted)), flush=True)
    types, relations = set(args.types.split(",")), set(args.allow_relations.split(","))
    sources = args.sources.split(",")
    with open_text(args.biolip) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 17:
                continue
            key = (f[0].lower(), f[4].strip().upper())
            if key in wanted:
                wanted[key].append(f)
    rows, none, inconsistent = [], 0, 0
    for (cid, code), recs in wanted.items():
        label = None
        for src in sources:
            vals = [math.log10(m) for f in recs for (_, _, m) in parse_affinities(f[SOURCE_COL[src]], types, relations)]
            if not vals:
                continue
            if max(vals) - min(vals) > args.max_spread:
                inconsistent += 1
                continue
            kinds = [k for f in recs for (k, _, _) in parse_affinities(f[SOURCE_COL[src]], types, relations)]
            label = (src, float(np.median(vals)), max(vals) - min(vals), len(vals), max(set(kinds), key=kinds.count))
            break
        if label is None:
            none += 1
            continue
        src, log_kd, spread, n, kind = label
        rows.append({"id": cid, "representative": 1, "ligand": code, "affinity_type": kind, "relation": "=",
                     "affinity_M": 10 ** log_kd, "logKd": round(log_kd, 4), "source": src, "n_values": n, "spread": round(spread, 3)})
    table = pd.DataFrame(rows)
    metal = {}
    for p in args.metal_from:
        ref = pd.read_csv(p, dtype={"id": str})
        metal.update({i.lower(): m for i, m in zip(ref["id"], ref["metal"]) if isinstance(m, str) and m})
    if len(table):
        table["metal"] = table["id"].map(metal).fillna("")
        table.to_csv(args.out, index=False)
    print("\nlabelled: %d | no usable value: %d | dropped for inconsistent values: %d" % (len(table), none, inconsistent))
    if len(table):
        print("by source: %s" % table["source"].value_counts().to_dict())
        print("by metal: %s" % table["metal"].replace("", "unknown").value_counts().to_dict())
        print("logKd: mean %.2f, sd %.2f (pKd mean %.2f)" % (table.logKd.mean(), table.logKd.std(), -table.logKd.mean()))
        print("wrote %s" % args.out)
    else:
        print("nothing labelled: run --peek to see what the affinity columns contain")


if __name__ == "__main__":
    main()
