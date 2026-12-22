"""Remove training ids that share a 30% sequence-identity cluster with any test id (213, CASF).

  python filter_by_cluster.py --clusters ../gpdock/clusters-by-entity-30.txt --train ids_trainval.txt \\
      --test ids_213.txt ids_casf.txt --out ids_trainval_clean.txt
The clusters file has one cluster per line, entries like 1ABC_1 (PDB id + entity number).
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clusters", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    read = lambda p: [l.strip().lower() for l in open(p) if l.strip()]
    train, test = read(args.train), set()
    for p in args.test:
        test |= set(read(p))
    cluster_of = {}
    with open(args.clusters) as fh:
        for k, line in enumerate(fh):
            for tok in line.split():
                cluster_of.setdefault(tok[:4].lower(), set()).add(k)
    banned = set()
    for cid in test:
        banned |= cluster_of.get(cid, set())
    same_id = [c for c in train if c in test]
    shared = [c for c in train if c not in test and cluster_of.get(c, set()) & banned]
    keep = [c for c in train if c not in test and not (cluster_of.get(c, set()) & banned)]
    open(args.out, "w").write("\n".join(keep) + "\n")
    print("train ids: %d | identical to a test id: %d | share a 30%% cluster with a test id: %d | kept: %d -> %s" % (
        len(train), len(same_id), len(shared), len(keep), args.out))
    print("test ids missing from the clusters file: %d of %d" % (sum(1 for c in test if c not in cluster_of), len(test)))


if __name__ == "__main__":
    main()
