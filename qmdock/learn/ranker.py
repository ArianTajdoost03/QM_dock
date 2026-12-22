"""LambdaRank re-scorer over docking poses of one complex (LightGBM), with grouped cross-validation helpers."""
import json
import os

import numpy as np

RMSD_LEVELS = (1.0, 2.0, 3.0, 4.0)
DEFAULT_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 3], num_leaves=15, learning_rate=0.05,
                      min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=5.0, lambdarank_truncation_level=10, label_gain=[0, 1, 3, 7, 15], verbose=-1,
                      num_threads=0, seed=7)


def relevance(rmsd):
    """Graded label: 4 for <=1 A, 3 for <=2 A, 2 for <=3 A, 1 for <=4 A, else 0."""
    r = np.asarray(rmsd, float)
    label = np.zeros(len(r), dtype=int)
    for k, cut in reversed(list(enumerate(RMSD_LEVELS))):
        label[r <= cut] = 4 - k
    return label


def group_sizes(ids):
    ids = np.asarray(ids)
    _, first, counts = np.unique(ids, return_index=True, return_counts=True)
    order = np.argsort(first)
    return counts[order]


def sort_by_group(table, key="id"):
    return table.sort_values(key, kind="stable").reset_index(drop=True)


class Ranker:
    def __init__(self, features, params=None, rounds=300):
        self.features = list(features)
        self.params = dict(DEFAULT_PARAMS, **(params or {}))
        self.rounds = rounds
        self.booster = None

    def fit(self, table, id_col="id", rmsd_col="rmsd", weights=None):
        import lightgbm as lgb
        table = sort_by_group(table, id_col)
        usable = table.groupby(id_col)[rmsd_col].transform("min") <= RMSD_LEVELS[-1]
        used = table[usable]
        if used.empty:
            raise ValueError("no complex has a pose within %.1f A in the training table" % RMSD_LEVELS[-1])
        data = lgb.Dataset(used[self.features].to_numpy(float), label=relevance(used[rmsd_col]),
                           group=group_sizes(used[id_col]), feature_name=self.features, free_raw_data=False)
        self.booster = lgb.train(self.params, data, num_boost_round=self.rounds)
        return self

    def predict(self, table):
        return self.booster.predict(table[self.features].to_numpy(float))

    def importance(self):
        gain = self.booster.feature_importance("gain")
        return sorted(zip(self.features, gain / max(gain.sum(), 1e-9)), key=lambda kv: -kv[1])

    def save(self, path):
        base = os.path.splitext(path)[0]
        self.booster.save_model(base + ".txt")
        with open(path, "w") as fh:
            json.dump({"features": self.features, "params": {k: v for k, v in self.params.items()},
                       "rounds": self.rounds, "booster": os.path.basename(base) + ".txt"}, fh, indent=2)

    @classmethod
    def load(cls, path):
        import lightgbm as lgb
        with open(path) as fh:
            meta = json.load(fh)
        model = cls(meta["features"], meta["params"], meta["rounds"])
        model.booster = lgb.Booster(model_file=os.path.join(os.path.dirname(os.path.abspath(path)), meta["booster"]))
        return model


def top_k_success(table, score_col, ks=(1, 3, 5, 10), cutoff=2.0, id_col="id", rmsd_col="rmsd", lower_is_better=True):
    """Fraction of complexes with a pose within `cutoff` A among the k best-scored poses."""
    out = {k: [] for k in ks}
    for _, g in table.groupby(id_col):
        order = np.argsort(g[score_col].to_numpy(float) * (1 if lower_is_better else -1), kind="stable")
        r = g[rmsd_col].to_numpy(float)[order]
        for k in ks:
            out[k].append(bool((r[:k] <= cutoff).any()))
    return {k: 100.0 * float(np.mean(v)) for k, v in out.items()}, {k: np.array(v) for k, v in out.items()}


def grouped_folds(ids, n_folds, seed=7, groups=None):
    """Split complex ids into folds; `groups` maps id -> cluster so related complexes stay together."""
    rng = np.random.default_rng(seed)
    ids = sorted(set(ids))
    key = (lambda i: groups.get(i, i)) if groups else (lambda i: i)
    clusters = sorted({key(i) for i in ids}, key=str)
    rng.shuffle(clusters)
    fold_of = {c: k % n_folds for k, c in enumerate(clusters)}
    return [[i for i in ids if fold_of[key(i)] == k] for k in range(n_folds)]


def cross_validate(table, features, n_folds=5, groups=None, params=None, rounds=300, seed=7, id_col="id"):
    """Out-of-fold learned scores (higher = better pose) for every pose in `table`."""
    table = sort_by_group(table, id_col)
    oof = np.full(len(table), np.nan)
    for held in grouped_folds(table[id_col].unique(), n_folds, seed, groups):
        test = table[id_col].isin(held).to_numpy()
        model = Ranker(features, params, rounds).fit(table[~test])
        oof[test] = model.predict(table[test])
    table = table.copy()
    table["learned"] = oof
    return table


def bootstrap_gain(hit_new, hit_old, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    diff = hit_new.astype(float) - hit_old.astype(float)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return 100 * diff.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)
