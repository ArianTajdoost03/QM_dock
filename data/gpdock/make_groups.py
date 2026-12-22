import argparse
import csv
from collections import defaultdict

from make_split import read_clusters, read_ids


def main():
    parser = argparse.ArgumentParser(description="Sequence-cluster groups for existing train/validation id lists, plus a leakage check against the test set")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--clusters", required=True)
    parser.add_argument("--out", default="groups.csv")
    args = parser.parse_args()
    cluster_of = read_clusters(args.clusters)
    train, val, test = read_ids(args.train), read_ids(args.val), read_ids(args.test)
    banned = set().union(*[cluster_of.get(cid, set()) for cid in test])
    for name, ids in (("train", train), ("validation", val)):
        leaked = [cid for cid in ids if cluster_of.get(cid, set()) & banned]
        print("%s: %d ids, %d share a sequence cluster with the test set%s" % (
            name, len(ids), len(leaked), " (first few: %s)" % ", ".join(leaked[:8]) if leaked else ""))
    sizes = defaultdict(int)
    group_of = {}
    for cid in train + val:
        found = sorted(cluster_of.get(cid, set()))
        group_of[cid] = "c%d" % found[0] if found else cid
        sizes[group_of[cid]] += 1
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "group"])
        for cid in train + val:
            writer.writerow([cid, group_of[cid]])
    crossing = {g for g in {group_of[c] for c in train} if g in {group_of[c] for c in val}}
    print("%d groups for %d ids; %d groups appear in both train and validation" % (len(sizes), len(group_of), len(crossing)))


if __name__ == "__main__":
    main()
