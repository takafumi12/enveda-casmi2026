"""PROP-122 段 0d gate 0 の本番 (`p122-s0`、.venv・CPU、数分): h_c1′ の主の学習の問いで G0a・G0b・G0c を数える (論点 2)。

主の学習の問い (p120_fit.h_table と同じ定義を h_c1′ に): use (旧の H の問いの表) ∧ 集合に正解 (p122/a_out の y ∧ A_a_inB) ∧ e1 の群あり
  (p122/e1h の has)。p120_fit の gen51 は h の C2b だけなので h_c1 には無い。
帯の重み (論点 1 の予備の 3 段目、R95 で G0a が外れたので使う): 主の学習の問いの正解の lib の帯の割合 p_b に対し w = 目標の帯の割合 / p_b
  (上限 5、p_b = 0 の帯は 0)。目標 = k1.json の band_target (MM2-A C1 と jnp_c1 の帯の割合の等しい重みの平均、h_c1′ を数える前に固定)。
G0a (形、重みつき): q25 ∈ [0.67, 0.86]・q50 ∈ [0.76, 0.91]・q75 ∈ [0.84, 0.95]・[0.95, 0.99) ≤ 0.10・< 0.5 ≤ 0.10
G0b: 正解の集合の被覆 ≥ 0.98 (use ∧ 表に正解 ∧ e1 あり の問いのうち集合に正解) ・ 正解の lib 1 位率 ∈ [0.80, 0.95]
     (**重みつきで読む = 司令の判断 (1)、両方の値を見た後の決定 = 事後の解釈**。重みなしも並記)
G0c: 問いの数 ≥ 150 かつ Kish の実効の数 ≥ 100
記述: 重みなしの形・目標の lane ごとの形 (重みを決めた lane = mm2a_0〜2 の C1 と jnp_c1)・library の順の MRR (集合の中、lib 降順・同点は fz、
  key で重複除去)・問い単位の特徴 (lib の最大・e1 の窓の生の点の最大・正解の e1 の生の点・正解の nref)・非正解に lib ≥ 0.99 がある問いの数、
  旧 h_c1 (同じ定義) と並べる
出力: experiments/evidence/p122-s0/gate0.json、data/processed/p122/gate0_w.parquet (問いごとの帯の重み、学習で使う)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p122_gate0.py
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s0')
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']


def shape(v, w=None):     # p122_k1.shape と同じ
    v = np.asarray(v, float)
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    o = np.argsort(v); v, w = v[o], w[o]
    cw = np.cumsum(w) / w.sum()

    def q(p):
        return float(v[np.searchsorted(cw, p)])
    b = pd.cut(v, BINS, labels=LBL)
    fr = {l: float(w[b == l].sum() / w.sum()) for l in LBL}
    return dict(n=int(len(v)), n_eff=float(w.sum() ** 2 / (w ** 2).sum()), q25=q(0.25), q50=q(0.5), q75=q(0.75),
                f_095_099=float(w[(v >= 0.95) & (v < 0.99)].sum() / w.sum()), f_lt05=float(w[v < 0.5].sum() / w.sum()),
                f_ge099=float(w[v >= 0.99].sum() / w.sum()), bands=fr)


def g0a(s):               # p122_k1.g0a と同じ
    ok = dict(q25=0.67 <= s['q25'] <= 0.86, q50=0.76 <= s['q50'] <= 0.91, q75=0.84 <= s['q75'] <= 0.95,
              f_095_099=s['f_095_099'] <= 0.10, f_lt05=s['f_lt05'] <= 0.10)
    return dict(ok=ok, pass_=all(ok.values()))


def per_query(A, E, use):
    """a_out (lane の全候補) と e1h の res から問いごとの表"""
    g = A.groupby('molecule_id', sort=False)
    t = A[A.y].sort_values('lib', ascending=False).drop_duplicates('molecule_id').set_index('molecule_id')
    tin = A[A.y & A.A_a_inB].groupby('molecule_id').size()
    oth = A[~A.y].groupby('molecule_id').lib.max()
    Q = pd.DataFrame(dict(lmax=g.lib.max()))
    Q['t_lib'] = t.lib.reindex(Q.index); Q['t_nref'] = t.nref.reindex(Q.index)
    Q['in_table'] = Q.t_lib.notna(); Q['in_set'] = tin.reindex(Q.index).fillna(0) > 0
    Q['oth_max'] = oth.reindex(Q.index).fillna(0.0)
    Q['lib_rank1'] = (Q.t_lib >= Q.oth_max) & (Q.t_lib > 0)
    Q['oth_ge099'] = Q.oth_max >= 0.99
    Q['use'] = [bool(use.get(m, False)) for m in Q.index]
    e1, e1max, e1t = [], [], []
    for m in Q.index:
        o = E.get(('h_c1', m)) or {}
        h = bool(o.get('has')) and 'pid' in o
        e1.append(h)
        e1max.append(float(np.max(o['top_f'])) if h and len(o['top_f']) else np.nan)
        yy = np.asarray(o['y']).astype(bool) if h else None
        e1t.append(float(np.max(o['score'][yy])) if h and yy.any() else np.nan)
    Q['e1'] = e1; Q['e1max'] = e1max; Q['t_e1raw'] = e1t
    # library の順の MRR (集合の中、lib 降順・同点は fz、key で重複除去、上位 25)
    S = A[A.A_a_inB].sort_values(['molecule_id', 'lib', 'fz'], ascending=[True, False, False], kind='stable').drop_duplicates(['molecule_id', 'key'])
    S['pos'] = S.groupby('molecule_id').cumcount() + 1
    r = S[S.y & (S.pos <= 25)].groupby('molecule_id').pos.min()
    Q['lib_order_rr'] = (1.0 / r.reindex(Q.index)).fillna(0.0)
    return Q


def main():
    import p117_score as S
    Qh, _ = S.h_queries()
    use = {m: u for l, m, u in zip(Qh.lane, Qh.molecule_id, Qh.use) if l == 'h_c1'}
    k1 = json.load(open(os.path.join(EV, 'k1.json')))
    tgt = k1['target']['band_target']
    new = per_query(pd.read_parquet(os.path.join(PR, 'p122/a_out/h_c1.parquet')),
                    pickle.load(open(os.path.join(PR, 'p122/e1h/e1h.pkl'), 'rb'))['res'], use)
    old = per_query(pd.read_parquet(os.path.join(PR, 'p120/a_out/h_c1.parquet')),
                    pickle.load(open(os.path.join(PR, 'p120/e1h/e1h.pkl'), 'rb'))['res'], use)
    out = dict(band_target=tgt, band_target_from=['mm2a_0', 'mm2a_1', 'mm2a_2 (C1 層)', 'jnp_c1 (C1 層)'], definition=__doc__.split('\n')[2:5])
    res = {}
    for nm, Q in (('h_c1p', new), ('h_c1_old', old)):
        base = Q.use & Q.in_table & Q.e1
        T = Q[base & Q.in_set]
        cover = float(T.shape[0] / max(1, base.sum()))
        v = T.t_lib.values
        b = pd.cut(v, BINS, labels=LBL)
        own = {l: float((b == l).mean()) for l in LBL}
        wb = {l: (min(5.0, tgt[l] / own[l]) if own[l] > 0 else 0.0) for l in LBL}
        w = np.array([wb[l] for l in b], float)
        su, sw = shape(v), shape(v, w)
        r1 = T.lib_rank1.values.astype(float)
        d = dict(n_queries_h_c1=int(len(Q)), n_use_table_e1=int(base.sum()), n_train=int(len(T)), cover=cover,
                 n_drop=dict(not_use=int((~Q.use).sum()), truth_not_in_table=int((Q.use & ~Q.in_table).sum()),
                             no_e1=int((Q.use & Q.in_table & ~Q.e1).sum()), truth_not_in_set=int((base & ~Q.in_set).sum())),
                 own_bands=own, w_by_band=wb, shape_unw=su, shape_w=sw, G0a_unw=g0a(su), G0a_w=g0a(sw),
                 lib_rank1_unw=float(r1.mean()), lib_rank1_w=float((w * r1).sum() / w.sum()),
                 lib_order_mrr_unw=float(T.lib_order_rr.mean()), lib_order_mrr_w=float((w * T.lib_order_rr).sum() / w.sum()),
                 query_feat_median={c: float(np.nanmedian(T[c])) for c in ('lmax', 'e1max', 't_e1raw', 't_nref', 't_lib')},
                 n_oth_ge099=int(T.oth_ge099.sum()), f_oth_ge099=float(T.oth_ge099.mean()))
        if nm == 'h_c1p':
            ok_a = d['G0a_w']['pass_']
            ok_b = dict(cover=cover >= 0.98, lib_rank1_w=0.80 <= d['lib_rank1_w'] <= 0.95)
            ok_c = dict(n=len(T) >= 150, kish=sw['n_eff'] >= 100)
            d['gate0'] = dict(G0a=ok_a, G0b=ok_b, G0c=ok_c, pass_=bool(ok_a and all(ok_b.values()) and all(ok_c.values())),
                              G0b_lib_rank1_unw_in_band=0.80 <= d['lib_rank1_unw'] <= 0.95,
                              reading='G0a・G0b は帯の重みつきで読む (G0b の重みつきは司令の判断 (1) = 両方の値を見た後の事後の解釈)')
            W = pd.DataFrame(dict(molecule_id=T.index.values, t_lib=v, band=np.asarray(b).astype(str), w_band=w))
            W.to_parquet(os.path.join(PR, 'p122/gate0_w.parquet'), index=False)
        res[nm] = d
    out.update(res)
    # 目標の lane の問い単位の特徴 (p120/feat の集合、C1 層、同じ定義の記述)
    P = pd.read_parquet(os.path.join(PR, 'p120/pred/per_mol.parquet'))
    tl = {}
    for grp, lanes in (('mm2a_C1', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('jnp_c1', ['jnp_c1'])):
        rows = []
        for l in lanes:
            F = pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'))
            F = F[F.molecule_id.astype(str).isin(set(P[(P.lane == l) & (P.layer == 'C1')].molecule_id.astype(str)))]
            g = F.groupby('molecule_id')
            t = F[F.y].sort_values('lib', ascending=False).drop_duplicates('molecule_id').set_index('molecule_id')
            q = pd.DataFrame(dict(lmax=g.lib.max(), e1max=g.e1_raw.max()))
            q['t_nref'] = t.nref.reindex(q.index); q['t_lib'] = t.lib.reindex(q.index)
            q['t_e1raw'] = t.e1_raw.reindex(q.index) if 'e1_raw' in t else np.nan
            rows.append(q)
        q = pd.concat(rows)
        tl[grp] = dict(n=int(len(q)), **{c: float(np.nanmedian(q[c])) for c in q.columns})
    out['target_lane_query_feat_median'] = tl
    out['target_shape'] = {k: {kk: k1['target'][k][kk] for kk in ('n', 'q25', 'q50', 'q75', 'f_095_099', 'f_lt05', 'lib_rank1')} for k in ('mm2a_C1', 'jnp_c1')}
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'gate0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    d = res['h_c1p']
    print('[p122 gate0]', json.dumps(dict(gate0=d['gate0'], n_train=d['n_train'], cover=d['cover'], shape_w=d['shape_w'], shape_unw=d['shape_unw'],
                                          lib_rank1_w=d['lib_rank1_w'], lib_rank1_unw=d['lib_rank1_unw'], n_drop=d['n_drop']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
