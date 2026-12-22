import argparse
import csv
import random
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="Metal-balanced subset of an id list, at most a few entries per sequence group")
    parser.add_argument("--ids", required=True)
    parser.add_argument("--reference", default="reference_table.csv")
    parser.add_argument("--groups", default="")
    parser.add_argument("--per-metal", type=int, default=300)
    parser.add_argument("--max-per-group", type=int, default=2)
    parser.add_argument("--metals", nargs="+", default=["Zn", "Mg", "Mn", "Ca"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ids = [line.strip().lower() for line in open(args.ids) if line.strip()]
    metal = {}
    with open(args.reference, newline="") as handle:
        for row in csv.DictReader(handle):
            metal.setdefault(row["id"].strip().lower(), row["metal"].strip())
    group = {}
    if args.groups:
        with open(args.groups, newline="") as handle:
            for row in csv.DictReader(handle):
                group[row["id"].strip().lower()] = row["group"].strip()
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    taken, per_group, chosen = defaultdict(int), defaultdict(int), []
    for cid in ids:
        m = metal.get(cid)
        key = group.get(cid, cid)
        if m not in args.metals or taken[m] >= args.per_metal or per_group[key] >= args.max_per_group:
            continue
        taken[m] += 1
        per_group[key] += 1
        chosen.append(cid)
    with open(args.out, "w") as handle:
        handle.write("\n".join(chosen) + "\n")
    print("%d ids written to %s: %s" % (len(chosen), args.out, dict(taken)))


if __name__ == "__main__":
    main()
