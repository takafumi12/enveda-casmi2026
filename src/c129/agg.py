"""PROP-129 まとめた C の点 (論点 6、rules.json score.agg)。手元 (scripts/p129_fit.py) と NB で同じ関数。numpy と pandas だけに依る"""
from __future__ import annotations
import numpy as np
import pandas as pd


def zscore(m, v):
    """分子 (m) の中で標準化 ((x − 平均) / SD、ddof 0)。SD = 0 (候補 1 本を含む) の分子は 0。返り値 (z, SD 0 の行数)"""
    s = pd.Series(np.asarray(v, float))
    g = s.groupby(np.asarray(m), sort=False)
    mu = g.transform('mean'); sd = g.transform(lambda x: x.std(ddof=0))
    z = np.where(sd.values > 0, (s.values - mu.values) / np.where(sd.values > 0, sd.values, 1.0), 0.0)
    return z, int((sd.values == 0).sum())


def agg_scores(obj, m, raws):
    """まとめた C の (並べの点 s, 守りの差の点 r)。binary: s = 8 seed の確率の平均・r = raw の平均。順位の目的: 分子の中で標準化した点の平均 (両方)"""
    raws = np.asarray(raws, float)
    if obj == 'binary':
        return (1 / (1 + np.exp(-raws))).mean(0), raws.mean(0)
    Z = np.stack([zscore(m, r)[0] for r in raws])
    z = Z.mean(0)
    return z, z
