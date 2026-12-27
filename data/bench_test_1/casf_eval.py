"""CASF-2016 style evaluation of docking runs on the core set (docking power by redocking, scoring power, ranking power).

  python casf_eval.py --coreset ../CASF-2016/power_ranking/CoreSet.dat --runs final=runs/casf/rmsd_results.csv --out casf_report

--runs  label=rmsd_results.csv from collect_rmsd.py. Docking power = top-k success (<= 2 A) of the real docking run.
        Scoring/ranking power use the predicted pKd of the top-ranked pose (top1_pkd), or -top1_e_final if the run has none.
Also writes <out>/<label>_score.dat ('#code score', prefer 'negative') for the official CASF python scripts.

CoreSet.dat is read as whitespace columns: code, resolution, year, logKa, ..., cluster (last column). The first parsed
rows are printed so you can check the columns; override with --logka-col / --cluster-col.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def read_coreset(path, logka_col, cluster_col):
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            tok = line.split()
            try:
                rows.append((tok[0].lower(), float(tok[logka_col]), tok[cluster_col]))
            except (ValueError, IndexError):
                continue
    table = pd.DataFrame(rows, columns=["id", "logKa", "cluster"])
    print("coreset: %d complexes, %d clusters; first rows: %s" % (len(table), table.cluster.nunique(),
                                                                  rows[:2]))
    return table


def predictive_index(exp, pred):
    num = den = 0.0
    for i in range(len(exp)):
        for j in range(i + 1, len(exp)):
            w = abs(exp[j] - exp[i])
            c = np.sign((exp[j] - exp[i]) * (pred[j] - pred[i]))
            num += w * c
            den += w
    return num / den if den else np.nan


def docking_power(frame):
    out = {"n_docked": int(len(frame))}
    for k, col in ((1, "top1_rmsd"), (3, "rmsd_top3_min"), (5, "rmsd_top5_min"), (10, "rmsd_top10_min")):
        if col in frame:
            out["top%d_le_2A" % k] = 100 * float((frame[col] <= 2).mean())
    out["top1_le_1A"] = 100 * float((frame.top1_rmsd <= 1).mean())
    out["top1_le_3A"] = 100 * float((frame.top1_rmsd <= 3).mean())
    out["median_rmsd_top1"] = float(frame.top1_rmsd.median())
    return out


def scoring_power(frame, value_col):
    x, y = frame[value_col].to_numpy(float), frame.logKa.to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return {}
    r = pearsonr(x, y)[0]
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    return {"n": int(len(x)), "pearson_R": float(r), "spearman": float(spearmanr(x, y)[0]), "kendall_tau": float(kendalltau(x, y)[0]),
            "SD": float(np.sqrt((resid ** 2).sum() / (len(x) - 1))), "RMSE": float(np.sqrt(((y - (slope * x + intercept)) ** 2).mean()))}


def ranking_power(frame, value_col):
    rhos, taus, pis, high, strict = [], [], [], 0, 0
    used = 0
    for _, g in frame.groupby("cluster"):
        g = g[np.isfinite(g[value_col]) & np.isfinite(g.logKa)]
        if len(g) < 3:
            continue
        used += 1
        pred, exp = g[value_col].to_numpy(float), g.logKa.to_numpy(float)
        rhos.append(spearmanr(pred, exp)[0])
        taus.append(kendalltau(pred, exp)[0])
        pis.append(predictive_index(exp, pred))
        high += int(np.argmax(pred) == np.argmax(exp))
        strict += int(np.array_equal(np.argsort(-pred), np.argsort(-exp)))
    if not used:
        return {}
    return {"clusters": used, "spearman_mean": float(np.nanmean(rhos)), "kendall_mean": float(np.nanmean(taus)),
            "PI": float(np.nanmean(pis)), "top1_best_binder_pct": 100 * high / used, "full_order_pct": 100 * strict / used}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coreset", required=True)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--logka-col", type=int, default=3)
    parser.add_argument("--cluster-col", type=int, default=-1)
    parser.add_argument("--out", default="casf_report")
    args = parser.parse_args()
    core = read_coreset(args.coreset, args.logka_col, args.cluster_col)
    os.makedirs(args.out, exist_ok=True)
    dock, score, rank = {}, {}, {}
    for spec in args.runs:
        label, path = spec.split("=", 1)
        table = pd.read_csv(path, dtype={"id": str})
        table["id"] = table["id"].astype(str).str.lower()
        merged = core.merge(table, on="id", how="inner")
        ok = merged[merged.top1_rmsd.notna()].copy()
        dock[label] = docking_power(ok)
        if "top1_pkd" in ok and ok.top1_pkd.notna().any():
            ok["strength"], ok["official"] = ok.top1_pkd, -ok.top1_pkd
        else:
            ok["strength"], ok["official"] = -ok.top1_e_final, ok.top1_e_final
        score[label], rank[label] = scoring_power(ok, "strength"), ranking_power(ok, "strength")
        with open(os.path.join(args.out, label + "_score.dat"), "w") as fh:
            fh.write("#code score\n")
            for cid, v in zip(ok.id, ok.official):
                fh.write("%s %.4f\n" % (cid, v))
    pd.set_option("display.width", 200)
    if dock:
        print("\nDOCKING POWER (redocking the core set; success = RMSD to crystal pose, % of docked complexes)")
        print(pd.DataFrame(dock).T.round(2).to_string())
    if score:
        print("\nSCORING POWER (Pearson R between predicted binding strength and logKa; higher is better)")
        print(pd.DataFrame(score).T.round(3).to_string())
    if rank:
        print("\nRANKING POWER (clusters of the same target ranked by predicted strength)")
        print(pd.DataFrame(rank).T.round(3).to_string())
    pd.DataFrame(dock).T.to_csv(os.path.join(args.out, "docking_power.csv"))
    pd.DataFrame(score).T.to_csv(os.path.join(args.out, "scoring_power.csv"))
    pd.DataFrame(rank).T.to_csv(os.path.join(args.out, "ranking_power.csv"))
    print("\nofficial-format score files in %s/ (use -p negative for run energies, -p positive for --preds)" % args.out)


if __name__ == "__main__":
    main()
