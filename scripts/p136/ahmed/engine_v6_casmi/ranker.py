"""LightGBM reranker (v6): query-grouped CV by structure, AVERAGE-TIE MRR (gate G5), bagged inference.

v6 changes: mrr_at uses the expected rank of the truth under random tie order (== average rank for one truth), so
row order never matters (np.lexsort used to break ties by row order, i.e. train structures first); cv_report shuffles
rows within each group before training and assigns folds by structure (structure_folds); final_order breaks score
ties in the submission by a provenance-neutral hash of the key.
"""
from __future__ import annotations

import hashlib
import pickle
from typing import Dict, List, Optional, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


def truth_rank(pred: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Per group (ascending unique g): expected 1-based position of the first truth when ties are broken uniformly at
    random = 1 + #(better) + #(tied non-truth) / (#tied truths + 1).  For one truth this is its average-tie rank.
    np.inf where the group has no truth."""
    pred = np.asarray(pred, np.float64); yy = np.asarray(y) > 0; g = np.asarray(g)
    ug, inv = np.unique(g, return_inverse=True)
    ng = len(ug)
    ts = np.full(ng, -np.inf)
    if yy.any():
        np.maximum.at(ts, inv[yy], pred[yy])
    has = np.zeros(ng, bool); has[inv[yy]] = True
    t_row = ts[inv]
    better = np.bincount(inv, weights=(pred > t_row).astype(np.float64), minlength=ng)
    tie_neg = np.bincount(inv, weights=((pred == t_row) & ~yy).astype(np.float64), minlength=ng)
    tie_pos = np.bincount(inv, weights=((pred == t_row) & yy).astype(np.float64), minlength=ng)
    r = 1.0 + better + tie_neg / (tie_pos + 1.0)          # tie_pos >= 1 wherever a truth exists
    return np.where(has, r, np.inf)


def mrr_at(pred: np.ndarray, y: np.ndarray, g: np.ndarray, k: int = 25) -> np.ndarray:
    """Reciprocal (average-tie) rank per group, 0 if the truth is absent or ranked beyond k.
    Returned in ascending order of the group ids; invariant to the row order (gate G5)."""
    r = truth_rank(pred, y, g)
    return np.where(r <= k, 1.0 / r, 0.0)


def group_sizes(g: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return np.diff(np.r_[starts, len(g)])


def shuffle_within_groups(g: np.ndarray, seed: int = 0) -> np.ndarray:
    """Permutation of rows that keeps groups contiguous (in their order) but shuffles rows inside each group."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(g)), g)) if np.all(g[1:] >= g[:-1]) else \
        np.concatenate([idx[rng.permutation(len(idx))] for idx in np.split(np.arange(len(g)), np.flatnonzero(np.diff(g)) + 1)])


def structure_folds(sid: np.ndarray, nfold: int = 5, seed: int = 0) -> np.ndarray:
    """Fold per row of `sid` (one fold per structure)."""
    usid = np.unique(sid)
    rng = np.random.default_rng(seed)
    f = dict(zip(usid, rng.integers(0, nfold, len(usid))))
    return np.array([f[s] for s in sid])


def _tie_hash(key: str) -> int:
    return int.from_bytes(hashlib.md5(str(key).encode()).digest()[:8], 'little')


def final_order(score: np.ndarray, keys: Sequence[str]) -> np.ndarray:
    """Submission order: score desc; exact ties broken by a hash of the score key (never by pool order, which puts
    train structures first)."""
    h = np.array([_tie_hash(k) for k in keys], np.uint64)
    return np.lexsort((h, -np.asarray(score, np.float64)))


DEFAULT_PARAMS = dict(
    objective='lambdarank', metric='None', learning_rate=0.03, num_leaves=63, min_data_in_leaf=40,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_depth=-1,
    lambdarank_truncation_level=30, label_gain=[0, 1], verbose=-1, num_threads=6,
)


class RankerBag:
    def __init__(self, features: Sequence[str], params: Optional[dict] = None, rounds: int = 600):
        self.features = list(features); self.params = dict(DEFAULT_PARAMS); self.boosters: List[lgb.Booster] = []
        if params:
            self.params.update(params)
        self.rounds = rounds

    def fit_one(self, X, y, g, w=None, seed=0, valid=None, rounds=None):
        p = dict(self.params); p['seed'] = seed; p['bagging_seed'] = seed; p['feature_fraction_seed'] = seed
        ds = lgb.Dataset(X, label=y, group=group_sizes(g), weight=w, feature_name=self.features, free_raw_data=False)
        if p['objective'] != 'lambdarank':
            ds = lgb.Dataset(X, label=y, weight=w, feature_name=self.features, free_raw_data=False)
        b = lgb.train(p, ds, num_boost_round=rounds or self.rounds)
        return b

    def fit(self, X, y, g, w=None, seeds=(0, 1, 2, 3), shuffle_seed: Optional[int] = 0):
        """Rows are shuffled within groups first (row order must carry no information)."""
        if shuffle_seed is not None:
            o = shuffle_within_groups(g, shuffle_seed)
            X, y, g = X[o], y[o], g[o]
            w = None if w is None else w[o]
        self.boosters = [self.fit_one(X, y, g, w, seed=s) for s in seeds]
        return self

    def predict(self, X, names=None) -> np.ndarray:
        """names: feature names of X's columns (if they differ from the training layout, columns are
        selected by name; features missing from X are filled with zeros)."""
        if names is not None and list(names) != self.features:
            pos = {n: i for i, n in enumerate(names)}
            Xs = np.zeros((X.shape[0], len(self.features)), np.float32)
            for j, f in enumerate(self.features):
                if f in pos:
                    Xs[:, j] = X[:, pos[f]]
            X = Xs
        return np.mean([b.predict(X, num_threads=self.params.get('num_threads', 6)) for b in self.boosters], axis=0)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(dict(features=self.features, params=self.params, rounds=self.rounds,
                             boosters=[b.model_to_string() for b in self.boosters]), f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        r = cls(d['features'], d['params'], d['rounds'])
        r.boosters = [lgb.Booster(model_str=s) for s in d['boosters']]
        return r


def cv_report(X, y, g, meta: pd.DataFrame, features, params=None, rounds=600, w=None, nfold=5,
              seeds=(0,), verbose=True, fold_seed=0):
    """Structure-grouped CV with average-tie MRR. meta has one row per group (gid, sid, fold, regime, ...), sorted by
    gid and aligned with unique(g). Returns ({'<regime>_<fold>': mrr, '<regime>_all': mrr}, out-of-fold predictions)."""
    meta = meta.sort_values('gid').reset_index(drop=True)
    gids = meta.gid.values
    gfold = structure_folds(meta.sid.values, nfold, fold_seed)
    row_fold = gfold[np.searchsorted(gids, g)]
    pred = np.zeros(len(y))
    for f in range(nfold):
        tr = row_fold != f; te = ~tr
        rb = RankerBag(features, params, rounds)
        ws = None if w is None else w[tr]
        rb.fit(X[tr], y[tr], g[tr], ws, seeds=seeds)
        pred[te] = rb.predict(X[te])
        if verbose:
            print(f'    fold {f} done', flush=True)
    rr = mrr_at(pred, y, g)
    meta = meta.copy(); meta['rr'] = rr
    out = {}
    for (reg, fo), grp in meta.groupby(['regime', 'fold']):
        out[f'{reg}_{fo}'] = float(grp.rr.mean())
    for reg, grp in meta.groupby('regime'):
        out[f'{reg}_all'] = float(grp.rr.mean())
    return out, pred
