"""Cross-validate and train the learned pose re-scorer on a table from learn_table.py.

  python learn_train.py --table learn_table.csv --out rescorer.json --split metal
  python learn_train.py --table learn_table.csv --out rescorer.json --split cluster --clusters clusters.csv

--split id       folds of complexes (optimistic if related complexes exist: same protein or ligand series)
--split cluster  folds of clusters from --clusters (CSV id,cluster); use sequence/ligand clusters for honest numbers
--split metal    leave one metal out (hardest; shows transfer to an unseen metal)
Out-of-fold results are compared with the fast score on the same poses, with bootstrap intervals.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd

from qmdock.learn.ranker import Ranker, bootstrap_gain, cross_validate, top_k_success

# centroid_dist is the distance to the site center, which the benchmark sets to the crystal ligand centroid: it leaks
# the answer (it carried 61% of the model's gain), so it is never used for training.
DROP = {"id", "pool_index", "rmsd", "metal", "logKd", "pool_best_rmsd", "run", "centroid_dist"}
LEAKY = {"fast_gap", "fast_rank_pct", "fast_z"}   # allowed: they only use the fast score of the same pool


def feature_list(table, drop_extra=()):
    return [c for c in table.columns if c not in DROP | set(drop_extra) and table[c].dtype != object]


def report(table, label, score_col, lower_is_better):
    rates, hits = top_k_success(table, score_col, lower_is_better=lower_is_better)
    print("%-26s top1 %5.1f  top3 %5.1f  top5 %5.1f  top10 %5.1f" % (label, rates[1], rates[3], rates[5], rates[10]))
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=("id", "cluster", "metal"), default="id")
    parser.add_argument("--clusters")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--drop", nargs="*", default=[], help="feature names to leave out (ablation)")
    parser.add_argument("--test-table", help="held-out table (the 213 benchmark): the final model is scored on it once")
    parser.add_argument("--exclude-ids", nargs="*", default=[], help="id lists never used for training (e.g. the 213 "
                        "and CASF ids); their rows are removed from --table")
    args = parser.parse_args()
    table = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in args.table], ignore_index=True)
    banned = set()
    for path in args.exclude_ids:
        banned |= {line.strip().lower() for line in open(path) if line.strip()}
    if banned:
        hit = table.id.astype(str).str.lower().isin(banned)
        print("excluded %d complexes that are in --exclude-ids" % table[hit].id.nunique())
        table = table[~hit]
    table = table[table.groupby("id").rmsd.transform("min") < 1e3]
    features = feature_list(table, args.drop)
    print("%d poses, %d complexes, %d features" % (len(table), table.id.nunique(), len(features)))
    reach = table.groupby("id").rmsd.min()
    print("complexes with a pose <=2 A in the table: %.1f%% (ceiling for any re-scorer)" % (100 * (reach <= 2).mean()))
    groups = None
    if args.split == "cluster":
        groups = dict(pd.read_csv(args.clusters).astype(str).values[:, :2])
    if args.split == "metal" and not (table.metal.fillna("") != "").any():
        raise SystemExit("the table has no metal labels; run: python add_reference.py --table %s --reference "
                         "../gpdock/reference_table.csv reference_table.csv" % args.table)
    if args.split == "metal":
        oof = []
        for metal in sorted(table.metal.dropna().unique()):
            test = table.metal == metal
            if test.sum() == 0 or table[~test].id.nunique() < 20:
                continue
            model = Ranker(features, rounds=args.rounds).fit(table[~test])
            part = table[test].copy()
            part["learned"] = model.predict(part)
            oof.append(part)
        scored = pd.concat(oof)
    else:
        scored = cross_validate(table, features, args.folds, groups, rounds=args.rounds)
    print("\nout-of-fold, success = a pose within 2 A among the k best-ranked")
    base = report(scored, "fast score (baseline)", "fast_score", True)
    new = report(scored, "learned re-scorer", "learned", False)
    for k in (1, 3):
        gain, lo, hi = bootstrap_gain(new[k], base[k])
        print("  top%d gain %+.1f points (95%% bootstrap %+.1f to %+.1f)" % (k, gain, lo, hi))
    print("\nby metal (top-1, baseline -> learned):")
    for metal, g in scored.groupby("metal"):
        a = top_k_success(g, "fast_score", ks=(1,))[0][1]
        b = top_k_success(g, "learned", ks=(1,), lower_is_better=False)[0][1]
        print("  %-3s n=%3d  %5.1f -> %5.1f" % (metal, g.id.nunique(), a, b))
    final = Ranker(features, rounds=args.rounds).fit(table)
    final.save(args.out)
    if args.test_table:
        test = pd.read_csv(args.test_table, dtype={"id": str})
        test = test[~test.id.isin(set(table.id))].copy()
        test["learned"] = final.predict(test)
        print("\nHELD-OUT TEST (%d complexes never used for fitting or model selection):" % test.id.nunique())
        base = report(test, "fast score (baseline)", "fast_score", True)
        new = report(test, "learned re-scorer", "learned", False)
        for k in (1, 3):
            gain, lo, hi = bootstrap_gain(new[k], base[k])
            print("  top%d gain %+.1f points (95%% bootstrap %+.1f to %+.1f)" % (k, gain, lo, hi))
        for metal, g in test.groupby("metal"):
            a = top_k_success(g, "fast_score", ks=(1,))[0][1]
            b = top_k_success(g, "learned", ks=(1,), lower_is_better=False)[0][1]
            print("  %-3s n=%3d  %5.1f -> %5.1f" % (metal, g.id.nunique(), a, b))
        test.to_csv(args.out.rsplit(".", 1)[0] + "_test_oof.csv", index=False)
    print("\nfeature importance (gain share), final model:")
    for name, share in final.importance()[:15]:
        print("  %-22s %5.1f%%" % (name, 100 * share))
    print("\nsaved %s" % args.out)
    scored.to_csv(args.out.rsplit(".", 1)[0] + "_oof.csv", index=False)


if __name__ == "__main__":
    main()
