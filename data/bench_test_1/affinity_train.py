"""Train the binding-affinity (pKd) model on crystal-pose interaction features.

  python affinity_train.py --train-table crystal_trainval.csv crystal_aff.csv --labels labels_pdbbind.csv labels_biolip.csv \\
      --cluster-file $GP/clusters-by-entity-30.txt --exclude-ids ids_casf.txt ids_213.txt \\
      --test crystal_213.csv=n213 crystal_casf.csv=casf --save ../../models/aff_final
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qmdock.learn import extra
from qmdock.learn.affinity import GBM, GBMMetal, add_features, design, save_model
from qmdock.learn.ranker import grouped_folds

SIZE_COLUMNS = ("n_heavy", "n_rot", "n_polar")


def read_table(*paths):
    table = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in paths], ignore_index=True)
    table["id"] = table["id"].str.lower()
    return table.drop_duplicates("id").reset_index(drop=True)


def read_ids(paths):
    ids = set()
    for path in paths:
        with open(path) as fh:
            ids |= {line.strip().lower() for line in fh if line.strip()}
    return ids


def cluster_groups(ids, cluster_file, groups_csv):
    mapping = {}
    if groups_csv:
        g = pd.read_csv(groups_csv, dtype=str)
        mapping.update({i.lower(): "g" + str(v) for i, v in zip(g.iloc[:, 0], g.iloc[:, 1])})
    if cluster_file:
        first = {}
        with open(cluster_file) as fh:
            for k, line in enumerate(fh):
                for tok in line.split():
                    first.setdefault(tok[:4].lower(), "c%d" % k)
        mapping.update({i: first[i] for i in ids if i in first})
    return {i: mapping.get(i, i) for i in ids}


def metrics(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 5:
        return {"n": int(len(y))}
    return {"n": int(len(y)), "pearson": float(pearsonr(p, y)[0]), "spearman": float(spearmanr(p, y)[0]),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2)))}


def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 16)))


def show(name, m):
    print("%-30s %6d %9.3f %9.3f %7.2f" % (name, m["n"], m.get("pearson", np.nan), m.get("spearman", np.nan), m.get("rmse", np.nan)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-table", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--exclude-ids", nargs="*", default=[])
    parser.add_argument("--groups")
    parser.add_argument("--cluster-file")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test", nargs="*", default=[])
    parser.add_argument("--save", required=True)
    args = parser.parse_args()

    labels = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in args.labels], ignore_index=True)
    labels["id"] = labels["id"].str.lower()
    labels = labels.drop_duplicates("id", keep="last").set_index("id")["logKd"]
    train = read_table(*args.train_table)
    train = train[train["id"].isin(set(labels.index) - read_ids(args.exclude_ids))].reset_index(drop=True)
    train["logKd"] = train["id"].map(labels)
    train = train[train["logKd"].notna()].reset_index(drop=True)
    train, cols = add_features(train)
    print("training complexes: %d, features: %d" % (len(train), len(cols)))
    y = -train["logKd"].to_numpy(float)
    medians = np.nanmedian(train[cols].to_numpy(float), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X = design(train, cols, medians)
    metal_col = cols.index("n_metal_bound")
    size_idx = [cols.index(c) for c in SIZE_COLUMNS]
    every = list(range(len(cols)))
    new = set(extra.names())
    base_idx = [i for i, c in enumerate(cols) if c not in new]
    makers = {"size only (ridge)": (make_ridge, size_idx), "terms (GBM)": (GBM, every),
              "terms (GBM + metal fine-tune)": (lambda: GBMMetal(metal_col), every)}
    if len(base_idx) < len(cols):
        makers["without plugin features (GBM)"] = (GBM, base_idx)
        print("plugin features in use: %s" % [c for c in cols if c in new])
    print("complexes bound to a metal: %d" % int((X[:, metal_col] > 0).sum()))

    groups = cluster_groups(list(train["id"]), args.cluster_file, args.groups)
    oof = {k: np.full(len(train), np.nan) for k in makers}
    for held in grouped_folds(list(train["id"]), args.folds, groups=groups):
        mask = train["id"].isin(held).to_numpy()
        for name, (make, idx) in makers.items():
            oof[name][mask] = make().fit(X[~mask][:, idx], y[~mask]).predict(X[mask][:, idx])
    print("\ncross-validation, whole sequence clusters held out:")
    print("%-30s %6s %9s %9s %7s" % ("model", "n", "pearson", "spearman", "rmse"))
    for name in makers:
        show(name, metrics(y, oof[name]))
    pd.DataFrame({"id": train["id"], "pKd": y, **oof}).to_csv(args.save + "_cv.csv", index=False)

    final = GBMMetal(metal_col).fit(X, y)
    save_model(args.save, cols, medians, final)
    print("\nsaved %s_meta.json, %s_gbmmetal_base.txt, %s_gbmmetal_fine.txt" % ((args.save,) * 3))

    fitted = {name: make().fit(X[:, idx], y) for name, (make, idx) in makers.items() if name != "terms (GBM + metal fine-tune)"}
    fitted["terms (GBM + metal fine-tune)"] = final
    for spec in args.test:
        path, name = spec.split("=", 1)
        test = read_table(path)
        test = test[test["logKd"].notna()].reset_index(drop=True)
        test, _ = add_features(test)
        for c in cols:
            if c not in test:
                test[c] = np.nan
        Xt, yt = design(test, cols, medians), -test["logKd"].to_numpy(float)
        print("\nTEST '%s' at crystal poses (%d complexes, never used for fitting):" % (name, len(test)))
        for mname, (_, idx) in makers.items():
            show(mname, metrics(yt, fitted[mname].predict(Xt[:, idx])))


if __name__ == "__main__":
    main()
