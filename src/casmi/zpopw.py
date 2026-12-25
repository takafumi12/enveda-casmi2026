"""知名度の重み直しの併記 ZPOPW (評価プロトコル §4.0.4、2026-11-14 ユーザー決定「並べて書こう」、候補 c1113-ZPOPW)。

EV1 の C2 は参照のある構造から参照を外して作った模擬なので、正解が test より有名な側に偏る (EV1.C2a の正解の pop の中央 4.75 対
参照の無い既知の天然物の代わり 2.48、docs/analysis/zero-base-2026-11-13.md §2.3)。C2a・C2b の分子に「目標の知名度の分布 / EV1 の
分布」の帯ごとの重みを掛けた D_EV1^w を、判定の D_EV1 と**並べて書く** (判定・tie の線・LB へ進める門・評価の組は変えない)。

  D_EV1^w = 0.2·C1 + 0.3·C2a^w + 0.3·C2b^w      (C1 は w = 1、層の中の重みつき平均)

重みの表 (分子ごとに固定、どの腕でも同じ表。腕ごとに作り直さない):
  pop        = log1p(#SID) + log1p(#PMID) (PubChem、data/processed/p136/feat_r/ev1.parquet の pop)
  正解の pop = 分子の正解の候補 (feat_r の y = 1、casmi.metric の key で付けた) の pop の最大
  目標の分布 C2a = feat_r の誤候補 (y = 0) のうち COCONUT にだけ在り train・library に無い構造 (p134/a_out の f_coco = 1 ∧ f_train = 0 ∧ f_lib = 0) の pop
            C2b = feat_r の誤候補のうち PubChem にだけ在る構造 (f_pconly = 1) の pop
  帯 BINS (右閉じ、pd.cut)。帯ごとの生の重み = 目標の割合 / EV1 の割合 (正解の pop が有る分子の中で)、層の中で平均 1 に直す
  正解の pop が無い分子 (正解が feat_r の窓に居ない、または正解が PubChem に無い) と C1 は w = 1。
  → 正解の pop が有る分子の重みの和はその分子の数のまま (窓に居ない分子との比 = recall の分は動かさない)

CI は判定の器と同じ塊の bootstrap (`judge.BootV114`、2,000 回、seed 20261108、層ごとに同じ seed で独立に引いて足す)。
重みつきの平均は同じ塊の添字で「Σ w·d / Σ w」を取るので、w = 1 なら既存の D_EV1 の点・SE と全桁一致する (tests/test_zpopw.py)。
s の τ (と交差の割りの SD) は重みなしの読みから借りる (`extra_from`)。重みで実効の分子が減るので seed の揺れも大きくなる見込みで、借りた τ は下側。

numpy・pandas だけ (rdkit を import しない)。
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from casmi.judge import BootV114, summ_v117

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
W_PATH = os.path.join(DATA, 'processed', 'zpopw', 'ev1_w.parquet')
FEAT_PATH = os.path.join(DATA, 'processed', 'p136', 'feat_r', 'ev1.parquet')
AOUT_PATH = os.path.join(DATA, 'processed', 'p134', 'a_out', 'ev1.parquet')
BINS = (-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.5, 11.0, 100.0)
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
LAY = ('C1', 'C2a', 'C2b')
NB, BSEED = 2000, 20261108                # 判定の器 (scripts/p134/fit.py) と同じ
TAU_D_EV1 = 0.0011                        # 評価プロトコル §4.0 の τ の既定 (基準の床)
N_EV1 = 1571
ROUND = 12                                # 重みは 12 桁に丸めて保存 (sha を版に依らず再現する)
# 重みの表の sha256 (table_sha、scripts/zpopw/build_weights.py が作った表。表を作り直したらここと評価プロトコル §4.0.4 を同時に替える)
SHA_W = '774bf9e878bf89d82d3ef8aa3c9c3cd6dede623724bbbbb9a6388e2f337ae8ee'


# ------------------------------------------------------------------ 重みの表
def band_index(pop) -> np.ndarray:
    """帯の番号 0..8 (右閉じ、pd.cut(BINS) と同じ)。範囲外は assert で落とす"""
    p = np.asarray(pop, float)
    assert np.isfinite(p).all(), 'pop に NaN'
    assert (p > BINS[0]).all() and (p <= BINS[-1]).all(), f'pop が帯の外 ({p.min()}, {p.max()})'
    return np.searchsorted(np.asarray(BINS[1:-1]), p, side='left')


def band_labels() -> list:
    return [f'({BINS[i]:g}, {BINS[i + 1]:g}]' for i in range(len(BINS) - 1)]


def build_table(ev1: pd.DataFrame, feat_path: str = FEAT_PATH, aout_path: str = AOUT_PATH):
    """分子ごとの重みの表と帯ごとの集計を作る。ev1: molecule_id・layer (EV1 の 1,571 分子)。
    返り値 (T, summary): T = molecule_id・layer・tpop・band・w・kind (C1 / reweighted / no_tpop)"""
    ev1 = ev1[['molecule_id', 'layer']].astype({'molecule_id': str}).reset_index(drop=True)
    assert ev1.molecule_id.is_unique and len(ev1) == N_EV1, f'EV1 の分子が {len(ev1)}'
    assert set(ev1.layer) == set(LAY)
    F = pd.read_parquet(feat_path, columns=['molecule_id', 'key', 'y', 'pop'])
    A = pd.read_parquet(aout_path, columns=['molecule_id', 'key', 'f_coco', 'f_train', 'f_lib', 'f_pconly'])
    assert len(F) > 0 and len(A) > 0
    F['molecule_id'] = F.molecule_id.astype(str); A['molecule_id'] = A.molecule_id.astype(str)
    assert not F.duplicated(['molecule_id', 'key']).any() and not A.duplicated(['molecule_id', 'key']).any()
    M = F.merge(A, on=['molecule_id', 'key'], how='left', validate='one_to_one')
    assert M[['f_coco', 'f_train', 'f_lib', 'f_pconly']].notna().all().all(), 'feat_r の行が A の集合に無い'
    assert set(M.molecule_id) <= set(ev1.molecule_id)
    tp = M[M.y == 1].groupby('molecule_id')['pop'].max()          # 正解の候補の pop の最大 (全部 NaN なら NaN)
    N = M[M.y == 0]
    tgt = {'C2a': N[(N.f_coco == 1) & (N.f_train == 0) & (N.f_lib == 0)]['pop'].dropna().values,
           'C2b': N[N.f_pconly == 1]['pop'].dropna().values}
    T = ev1.copy()
    T['tpop'] = T.molecule_id.map(tp).astype(float)
    T['band'] = -1
    T['w'] = 1.0
    T['kind'] = np.where(T.layer == 'C1', 'C1', 'no_tpop')
    summ = dict(bins=list(BINS), band_labels=band_labels(), layers={})
    for c in ('C2a', 'C2b'):
        mk = (T.layer == c).values & T.tpop.notna().values
        b = band_index(T.tpop.values[mk])
        pe = np.bincount(b, minlength=len(BINS) - 1) / mk.sum()
        bt = band_index(tgt[c])
        pt = np.bincount(bt, minlength=len(BINS) - 1) / len(bt)
        raw = np.where(pe > 0, pt / np.where(pe > 0, pe, 1), 0.0)
        wm = raw[b]
        wm = wm / wm.mean()
        wm = np.round(wm, ROUND)
        T.loc[mk, 'band'] = b; T.loc[mk, 'w'] = wm; T.loc[mk, 'kind'] = 'reweighted'
        wl = T.w.values[(T.layer == c).values]
        nb_ = np.bincount(b, minlength=len(BINS) - 1)
        summ['layers'][c] = dict(
            n=int((T.layer == c).sum()), n_reweighted=int(mk.sum()), n_no_tpop=int(((T.layer == c) & T.tpop.isna()).sum()),
            n_truth_in_window_pop_nan=int(sum(1 for m in T.molecule_id[(T.layer == c).values & T.tpop.isna().values] if m in tp.index)),
            n_target_rows=int(len(bt)), target_pop_median=float(np.median(tgt[c])), ev1_tpop_median=float(np.median(T.tpop.values[mk])),
            target_mass_in_empty_bands=float(pt[pe == 0].sum()),
            bands=[dict(band=band_labels()[i], n_ev1=int(nb_[i]), ev1_share=float(pe[i]), target_share=float(pt[i]),
                        w=float(wm[b == i][0]) if nb_[i] else None) for i in range(len(BINS) - 1)],
            ess_reweighted=float(wm.sum() ** 2 / (wm ** 2).sum()), ess_layer=float(wl.sum() ** 2 / (wl ** 2).sum()),
            w_min=float(wm.min()), w_max=float(wm.max()))
    summ['n'] = {c: int((T.layer == c).sum()) for c in LAY}
    summ['sha256'] = table_sha(T)
    return T, summ


def table_sha(T: pd.DataFrame) -> str:
    """分子ごとの重みの sha256 (molecule_id で並べた「molecule_id\\tlayer\\tw (小数 12 桁)」の行)"""
    S = T[['molecule_id', 'layer', 'w']].sort_values('molecule_id')
    s = ''.join(f'{m}\t{l}\t{w:.{ROUND}f}\n' for m, l, w in zip(S.molecule_id, S.layer, S.w))
    return hashlib.sha256(s.encode()).hexdigest()


def load_w(ids=None, path: str = W_PATH, sha: str | None = SHA_W) -> pd.DataFrame:
    """重みの表 (molecule_id を index)。sha が違う・分子が欠ける・NaN・負は assert で落とす。ids を渡すとその順に並べる"""
    assert os.path.exists(path), f'重みの表が無い: {path} (scripts/zpopw/build_weights.py)'
    T = pd.read_parquet(path)
    T['molecule_id'] = T.molecule_id.astype(str)
    assert T.molecule_id.is_unique and len(T) == N_EV1, f'重みの表の分子が {len(T)} (EV1 は {N_EV1})'
    assert T.w.notna().all() and (T.w >= 0).all(), '重みに NaN か負'
    assert (T.w[T.layer == 'C1'] == 1).all(), 'C1 の重みが 1 でない'
    if sha is not None:
        got = table_sha(T)
        assert got == sha, f'重みの表の sha が違う: {got} (固定 {sha})。表を作り直したなら casmi.zpopw.SHA_W と §4.0.4 を替える'
    T = T.set_index('molecule_id')
    if ids is not None:
        ids = pd.Index(pd.Series(ids).astype(str))
        miss = ids.difference(T.index)
        assert len(miss) == 0, f'重みの表に居ない分子 {len(miss)} (例 {list(miss[:3])})'
        T = T.reindex(ids)
    return T


# ------------------------------------------------------------------ 読み
def _wcell(d, w, cl, nb, seed):
    """1 層: 重みなし・重みつきの点と bootstrap の B 本 (同じ塊の添字 = paired)"""
    bt = BootV114(cl, nb, seed)
    out, reps = {}, {}
    for nm, ww in (('raw', np.ones(len(d))), ('w', w)):
        S = np.bincount(bt.inv, weights=d * ww, minlength=len(bt.u))
        C = np.bincount(bt.inv, weights=ww, minlength=len(bt.u))
        cs = C[bt.idx].sum(-1); ss = S[bt.idx].sum(-1)
        pt = float((d * ww).sum() / ww.sum())
        b = np.where(cs > 0, ss / np.maximum(cs, 1e-300), pt)
        out[nm] = dict(pt=pt, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), se=float(np.std(b)),
                       n_boot_empty=int((cs == 0).sum()))
        reps[nm] = b
    out['n'] = int(len(d)); out['n_cl'] = int(len(bt.u)); out['ess'] = float(w.sum() ** 2 / (w ** 2).sum())
    return out, reps


def _extra(src, key):
    """重みなしの読み (pair_read の形 {cell: {se, s}}) から se 以外の分散 (τ² + SD_split²/5) を借りる"""
    if src is None or key not in src or src[key] is None:
        return None
    e = src[key]
    if 's' in e and 'se' in e:
        return float(np.sqrt(max(e['s'] ** 2 - e['se'] ** 2, 0.0)))
    return e.get('tau')


def contrast(X: pd.DataFrame, a: str, b: str, w=None, extra_from: dict | None = None, tau_d: float | None = TAU_D_EV1,
             nb: int = NB, seed: int = BSEED, sha: str | None = SHA_W) -> dict:
    """腕 a − 腕 b の D_EV1 と D_EV1^w を並べる。

    X: 分子ごとの表 (molecule_id・layer・腕 a・腕 b の列、cl が無ければ遠い帯の表の cl = 判定の器と同じ roles_v1 の塊)
    w: 重み (X と同じ順の配列)。None なら load_w(X.molecule_id) (sha を確かめる)
    extra_from: 重みなしの読み ({'C1': {'se', 's'}, …, 'D_EV1x' か 'D_EV1': {…}})。s² − se² を τ として両方の読みに足す
    tau_d: extra_from が無いときの D の τ (既定 §4.0 の 0.0011)。層は extra_from が無ければ τ なし
    """
    X = X.reset_index(drop=True)
    for c in ('molecule_id', 'layer', a, b):
        assert c in X.columns, f'列 {c} が無い'
    if 'cl' not in X.columns:
        from casmi.farband import load_tc
        X = X.assign(cl=load_tc(X.molecule_id).cl.values)
    if w is None:
        w = load_w(X.molecule_id, sha=sha).w.values
    w = np.asarray(w, float)
    assert len(w) == len(X) and np.isfinite(w).all() and (w >= 0).all()
    lay = X.layer.values
    assert (w[lay == 'C1'] == 1).all(), 'C1 の重みは 1'
    d = (X[a] - X[b]).values.astype(float)
    assert np.isfinite(d).all(), '差に NaN'
    cl = X.cl.values.astype(str)
    cells, reps = {}, {}
    for c in LAY:
        mk = lay == c
        assert mk.any(), f'{c} の分子が無い'
        cells[c], reps[c] = _wcell(d[mk], w[mk], cl[mk], nb, seed)
        for nm, ww in (('raw', np.ones(mk.sum())), ('w', w[mk])):
            cells[c][nm]['lvl_a'] = float(np.average(X[a].values[mk], weights=ww))
            cells[c][nm]['lvl_b'] = float(np.average(X[b].values[mk], weights=ww))
    dkey = None
    if extra_from is not None:
        dkey = 'D_EV1x' if 'D_EV1x' in extra_from else ('D_EV1' if 'D_EV1' in extra_from else None)
    t_d = _extra(extra_from, dkey) if dkey else tau_d
    R = dict(pair=f'{a} − {b}', sha_w=sha if sha is not None else 'unchecked', cells={}, tau=dict(D=t_d, src='extra_from' if dkey else 'tau_d'))
    for c in LAY:
        t = _extra(extra_from, c)
        R['tau'][c] = t
        R['cells'][c] = dict(n=cells[c]['n'], n_cl=cells[c]['n_cl'], ess=cells[c]['ess'],
                             raw=dict(**_s(cells[c]['raw'], reps[c]['raw'], t)), w=dict(**_s(cells[c]['w'], reps[c]['w'], t)),
                             w_minus_raw=dict(pt=cells[c]['w']['pt'] - cells[c]['raw']['pt'],
                                              lo=float(np.percentile(reps[c]['w'] - reps[c]['raw'], 2.5)),
                                              hi=float(np.percentile(reps[c]['w'] - reps[c]['raw'], 97.5))))
    for nm, key in (('raw', 'D_EV1'), ('w', 'D_EV1w')):
        pt = sum(W[c] * cells[c][nm]['pt'] for c in W)
        bb = sum(W[c] * reps[c][nm] for c in W)
        R[key] = summ_v117(pt, bb, tau=t_d)
        R[key]['lvl_a'] = sum(W[c] * cells[c][nm]['lvl_a'] for c in W)
        R[key]['lvl_b'] = sum(W[c] * cells[c][nm]['lvl_b'] for c in W)
    bw = sum(W[c] * (reps[c]['w'] - reps[c]['raw']) for c in W)
    R['Dw_minus_D'] = dict(pt=R['D_EV1w']['pt'] - R['D_EV1']['pt'], lo=float(np.percentile(bw, 2.5)), hi=float(np.percentile(bw, 97.5)))
    R['ratio_Dw_D'] = R['D_EV1w']['pt'] / R['D_EV1']['pt'] if abs(R['D_EV1']['pt']) > 1e-9 else None
    R['note'] = '併記 (§4.0.4)。判定・tie の線・LB へ進める門は D_EV1 のまま。τ は重みなしの読みから借りた (下側)'
    return R


def _s(cell, b, tau):
    o = summ_v117(cell['pt'], b, tau=tau)
    if tau is None:
        o.update(lo_s=o['lo'], hi_s=o['hi'], s=o['se'])
    o.update(lvl_a=cell['lvl_a'], lvl_b=cell['lvl_b'])
    return o


def read(mol_ids, layer, x, a, extra_from: dict | None = None, **kw) -> dict:
    """判定の器から 1 行で呼ぶ形: 分子 id・層・腕 x と相手 a の分子ごとの RR (同じ順) → contrast(x − a)。
    例 (scripts/p136/s3_guard_rm.py の pair_read の後): out['zpopw'] = ZP.read(E.molecule_id, lay, x, a, extra_from=out)"""
    X = pd.DataFrame(dict(molecule_id=pd.Series(mol_ids).astype(str).values, layer=np.asarray(layer), _x=np.asarray(x, float),
                          _a=np.asarray(a, float)))
    R = contrast(X, '_x', '_a', extra_from=extra_from, **kw)
    R['pair'] = 'x − a'
    return R


def summary_line(R: dict) -> str:
    e, f = R['D_EV1'], R['D_EV1w']
    c = R['cells']
    return (f"D_EV1 {e['pt']:+.4f} [{e['lo_s']:+.4f}, {e['hi_s']:+.4f}] / 知名度の重み直し D_EV1^w {f['pt']:+.4f} "
            f"[{f['lo_s']:+.4f}, {f['hi_s']:+.4f}] (差 {R['Dw_minus_D']['pt']:+.4f}) / C2a {c['C2a']['raw']['pt']:+.4f} → {c['C2a']['w']['pt']:+.4f}"
            f" (有効 {c['C2a']['ess']:.0f}/{c['C2a']['n']})・C2b {c['C2b']['raw']['pt']:+.4f} → {c['C2b']['w']['pt']:+.4f}"
            f" (有効 {c['C2b']['ess']:.0f}/{c['C2b']['n']})")
