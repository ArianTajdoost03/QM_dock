import argparse
import csv
import os
import random
from collections import defaultdict


def read_ids(path):
    with open(path) as handle:
        return [line.strip().lower() for line in handle if line.strip()]


def read_metals(path):
    out = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(row["id"].strip().lower(), row["metal"].strip())
    return out


def read_clusters(path):
    cluster_of = defaultdict(set)
    with open(path) as handle:
        for number, line in enumerate(handle):
            for member in line.split():
                cluster_of[member.split("_")[0].lower()].add(number)
    return cluster_of


def main():
    parser = argparse.ArgumentParser(description="Leakage-safe train/validation split of the GPDOCK entries")
    parser.add_argument("--pool", nargs="+", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--reference", default="reference_table.csv")
    parser.add_argument("--clusters")
    parser.add_argument("--per-metal", type=int, default=60)
    parser.add_argument("--max-per-cluster", type=int, default=3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()

    test = set(read_ids(args.test))
    pool = []
    for path in args.pool:
        for cid in read_ids(path):
            if cid not in pool:
                pool.append(cid)
    metals = read_metals(args.reference)
    removed_same = [cid for cid in pool if cid in test]
    keep = [cid for cid in pool if cid not in test]
    removed_cluster = []
    cluster_of = {}
    if args.clusters:
        cluster_of = read_clusters(args.clusters)
        banned = set().union(*[cluster_of.get(cid, set()) for cid in test])
        removed_cluster = [cid for cid in keep if cluster_of.get(cid, set()) & banned]
        keep = [cid for cid in keep if cid not in set(removed_cluster)]
    else:
        print("WARNING: no --clusters file given, only identical PDB ids were removed (similar proteins may leak)")
    rng = random.Random(args.seed)
    group_of = {}
    for cid in keep:
        found = sorted(cluster_of.get(cid, set())) if args.clusters else []
        group_of[cid] = "c%d" % found[0] if found else cid
    rng.shuffle(keep)
    taken = defaultdict(int)
    thinned = []
    for cid in keep:
        if taken[group_of[cid]] < args.max_per_cluster:
            taken[group_of[cid]] += 1
            thinned.append(cid)
    removed_redundant = len(keep) - len(thinned)
    keep = thinned
    by_metal = defaultdict(list)
    for cid in keep:
        by_metal[metals.get(cid, "?")].append(cid)
    train, val = [], []
    for metal, ids in sorted(by_metal.items()):
        ids = ids[:args.per_metal]
        labels = sorted({group_of[i] for i in ids})
        rng.shuffle(labels)
        held = set(labels[:int(round(len(labels) * args.val_fraction))])
        val += [i for i in ids if group_of[i] in held]
        train += [i for i in ids if group_of[i] not in held]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "groups.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "group"])
        for cid in train + val:
            writer.writerow([cid, group_of[cid]])
    for name, ids in (("ids_train.txt", train), ("ids_val.txt", val)):
        with open(os.path.join(args.out, name), "w") as handle:
            handle.write("\n".join(ids) + "\n")
    print("pool %d | removed as identical to the test set %d | removed as same 30%% sequence cluster %d | "
          "removed as redundant (more than %d per cluster) %d" % (len(pool), len(removed_same), len(removed_cluster),
                                                                  args.max_per_cluster, removed_redundant))
    for metal, ids in sorted(by_metal.items()):
        print("  %-3s available %5d  used %3d" % (metal, len(ids), min(len(ids), args.per_metal)))
    print("train %d  validation %d  (test set: %d complexes, never used for fitting)" % (len(train), len(val), len(test)))


if __name__ == "__main__":
    main()
