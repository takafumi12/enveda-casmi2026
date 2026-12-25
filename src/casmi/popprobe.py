"""PROP-149 P1: A の集合 (C の表の行) を知名度 pop だけで並べた list (POPPROBE、情報のための提出)。

手元の模擬 (scripts/p149/sim.py の P_v3) と提出 NB (casmi26-p149-src の最後のセル) で同じ関数を使う。NB には make_nb がこの file の本文を
そのまま埋め込むので、import は標準の library・numpy・pandas だけにする。

規則 (submission-p149-rule):
  1. 分子ごとに A の lib の最大 ≥ LIB_T (0.7) なら印の分子 = 当たりえない固定の 1 個 HE ([He]) を書く (空の list は公式 metric が落とす)
  2. 他の分子は pop を float16 に落としてから降順、同点は sha256(key) の昇順、pop の欠けは最下位
  3. 重複は metric の key (列 mkey) で除き (先に来た行を残す)、上位 K (25)
"""
import hashlib

import numpy as np
import pandas as pd

LIB_T = 0.7
K = 25
HE = '[He]'
NA_POP = -9.0


def order(df):
    """df: C の表の行 (列 molecule_id・key・mkey・pop・lib)。返り値: {molecule_id: (flag, 行の index の list)}。flag の分子は空の list"""
    for c in ('molecule_id', 'key', 'mkey', 'pop', 'lib'):
        assert c in df.columns, ('[p149] C の表に列が無い', c)
    assert len(df) > 0, '[p149] C の表が空'
    d = pd.DataFrame({'m': df.molecule_id.astype(str).values, 'key': df.key.astype(str).values, 'mkey': df.mkey.astype(object).values,
                      'lib': pd.to_numeric(df.lib, errors='coerce').values.astype(float)}, index=df.index)
    p = pd.to_numeric(df['pop'], errors='coerce').values.astype(np.float16).astype(float)
    d['p'] = np.where(np.isfinite(p), p, NA_POP)
    d['h'] = [hashlib.sha256(k.encode()).hexdigest() for k in d.key]
    out = {}
    for m, g in d.groupby('m', sort=False):
        lmax = np.nanmax(g.lib.values) if np.isfinite(g.lib.values).any() else 0.0
        if lmax >= LIB_T:
            out[m] = (True, [])
            continue
        s = g.sort_values(['p', 'h'], ascending=[False, True], kind='mergesort')
        seen, idx = set(), []
        for i, mk in zip(s.index, s.mkey):
            if mk is None or (isinstance(mk, float) and np.isnan(mk)) or mk in seen:
                continue
            seen.add(mk); idx.append(i)
            if len(idx) == K:
                break
        out[m] = (False, idx)
    return out


def rr(df, y='y'):
    """手元の確かめ: 分子ごとの RR (印の分子は 0)。df は order と同じ列 + 正解の印 y"""
    o = order(df)
    yy = df[y].values.astype(bool)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    res = {}
    for m, (fl, idx) in o.items():
        if fl:
            res[m] = 0.0
            continue
        hit = [r for r, i in enumerate(idx) if yy[pos[i]]]
        res[m] = 1.0 / (hit[0] + 1) if hit else 0.0
    return res
