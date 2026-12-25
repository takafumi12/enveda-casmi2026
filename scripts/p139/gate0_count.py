"""PROP-139 gate 0 (起案の段、.venv・CPU 数分): [M+H]+ の無い陽イオンの分子が EV1 と C の学習の問い (H・np) に何分子あり、
そのうち正解が C の候補の集合に入る分子が何分子か、今の C の順予測 (GLACIER) の列の有る率と NPX+守り の RR を数える。

分子の型 (spectrum の adduct で、ionization は positive / negative):
  MH      : 陽イオンの [M+H]+ を 1 本以上持つ
  N1p     : MH でなく、[M+NH4]+ か [M-H2O+H]+ を 1 本以上持つ (PROP-097 の N1A の付け替えの対象 = proxy を作れる分子)
  N1x     : MH でも N1p でもなく、陽イオンを 1 本以上持つ ([M+Na]+・[M+K]+・[M]+ 等だけ。付け替えの対象外)
  NEG     : 陰イオンだけ
N1p のうち ICE の有限の点がある分子 (= 本番の攻めの N1_SCOPE97 'ice' の対象) も数える。
出力: experiments/evidence/p139-gate0/counts.json (分子ごとの表は書かない)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
OUT = os.path.join(ROOT, 'experiments/evidence/p139-gate0')
GL_COLS = ['gl_z', 'gl_rank', 'gl_mrank', 'gl_mgap']
ICE_COLS = ['ice_z', 'ice_rank', 'ice_mrank', 'ice_mgap']
PROXY = {'[M+NH4]+', '[M-H2O+H]+'}


def mol_type(T):
    pos = T.ionization_mode.astype(str).str.lower().str.startswith('pos')
    g = T.assign(pos=pos, mh=pos & (T.adduct == '[M+H]+'), px=pos & T.adduct.isin(PROXY)).groupby('molecule_id')
    a = g.agg(pos=('pos', 'any'), mh=('mh', 'any'), px=('px', 'any'), n_spec=('adduct', 'size'))
    t = np.where(a.mh, 'MH', np.where(a.px, 'N1p', np.where(a.pos, 'N1x', 'NEG')))
    return pd.Series(t, index=a.index, name='mtype')


def cover(F):
    """分子ごと: 正解が集合に居るか・GL / ICE の列の有限が 1 行以上か・正解の行の GL 列が有限か・正解と同じ式の候補の数"""
    F = F.copy()
    F['gl_any'] = F[[c for c in GL_COLS if c in F]].notna().any(axis=1)
    F['ice_any'] = F[[c for c in ICE_COLS if c in F]].notna().any(axis=1)
    g = F.groupby('molecule_id')
    out = pd.DataFrame(dict(n_cand=g.size(), truth_in=g.y.max().astype(bool), gl_mol=g.gl_any.any(), ice_mol=g.ice_any.any()))
    tr = F[F.y == 1].drop_duplicates('molecule_id').set_index('molecule_id')
    out['truth_gl'] = tr.gl_any.reindex(out.index).fillna(False).astype(bool)
    if 'formula' in F:
        nf = F.groupby(['molecule_id', 'formula']).size().rename('n_same_f').reset_index()
        trf = tr[['formula']].reset_index().merge(nf, on=['molecule_id', 'formula'], how='left').set_index('molecule_id').n_same_f
        out['n_same_f'] = trf.reindex(out.index)
    return out


def summarize(D, by):
    rows = {}
    for k, d in D.groupby(by):
        k = '|'.join(map(str, k)) if isinstance(k, tuple) else str(k)
        r = dict(n=int(len(d)), truth_in=int(d.truth_in.sum()), gl_mol_rate=round(float(d.gl_mol.mean()), 3),
                 ice_mol_rate=round(float(d.ice_mol.mean()), 3), truth_gl_rate=round(float(d.truth_gl[d.truth_in].mean()), 3) if d.truth_in.any() else None)
        if 'n_same_f' in d:
            r['truth_in_same_f_ge2'] = int((d.truth_in & (d.n_same_f >= 2)).sum())
        if 'rr' in d:
            c = d[d.truth_in]
            r.update(rr_mean_all=round(float(d.rr.mean()), 4), rr_mean_in=round(float(c.rr.mean()), 4) if len(c) else None,
                     headroom_rr_in=round(float((1 - c.rr).sum()), 2), top1_in=int((c.rr == 1).sum()))
        rows[k] = r
    return rows


def main():
    rep = {}
    # ---- EV1 (主の組)
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'layer', 'source'])
    cols = ['molecule_id', 'y', 'formula'] + GL_COLS + ICE_COLS
    F = pd.read_parquet(os.path.join(PR, 'p134/feat/ev1.parquet'), columns=[c for c in cols if c not in ('gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap')])
    n_miss = len(M) - F.molecule_id.nunique()
    assert len(F) > 0 and 0 <= n_miss <= 5, ('[p139 g0] EV1 の表の分子数が meta と大きく違う', F.molecule_id.nunique(), len(M))
    rep['ev1_no_candidates'] = int(n_miss)   # 候補 0 の分子 (正解は集合に居ない扱い)
    C = cover(F).reindex(M.molecule_id)
    for c in ('truth_in', 'gl_mol', 'ice_mol', 'truth_gl'):
        C[c] = C[c].fillna(False).astype(bool)
    C['n_cand'] = C.n_cand.fillna(0)
    mt = mol_type(T)
    assert mt.index.nunique() == len(M), ('[p139 g0] spectrum の分子数が meta と違う', mt.index.nunique(), len(M))
    S1 = pd.read_parquet(os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet'), columns=['molecule_id', 'X_on', 'A_on'])
    D = M.set_index('molecule_id').join(mt).join(C).join(S1.set_index('molecule_id').rename(columns={'X_on': 'rr'}))
    assert D.rr.notna().all() and D.mtype.notna().all()
    # ICE 有限 (攻めの N1-ice の印) は表の ice 列で
    rep['ev1_by_type'] = summarize(D, 'mtype')
    rep['ev1_by_type_layer'] = summarize(D, ['mtype', 'layer'])
    rep['ev1_n1p_ice'] = summarize(D[D.mtype == 'N1p'], 'ice_mol')
    rep['ev1_n1p_by_layer_source'] = summarize(D[D.mtype == 'N1p'], ['layer', 'source'])
    # D_EV1 の重みでの伸びしろ (正解が集合に居る N1p の 1 − RR の和を層の分子数で割り層の重みを掛ける)
    W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
    nl = M.layer.value_counts()
    hd = {}
    for t in ('N1p', 'N1x'):
        d = D[(D.mtype == t) & D.truth_in]
        hd[t] = round(float(sum(W[l] * (1 - g.rr).sum() / nl[l] for l, g in d.groupby('layer'))), 4)
    rep['ev1_dev1_headroom_if_all_top1'] = hd
    # ---- 設計レビュー 1 巡目 m2・m4・R2・B1 の追加の数え
    n1 = D[D.mtype == 'N1p']
    rep['ev1_n1p_ncand'] = {k: float(v) for k, v in n1.n_cand.describe(percentiles=[.1, .5, .9]).items()}
    Tp = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    Tp = Tp[Tp.molecule_id.isin(set(n1.index)) & Tp.adduct.isin(PROXY)]
    H2O, NH3P = 18.010565, 18.033823
    def ok(r):   # cell 24 の n1_proxy の cut (NH4: mz < M + 1.007276 − 1.5、WL: mz < prec − 1.5) の後に正の強度の peak が残るか
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        lim = (r.precursor_mz - NH3P + 1.007276 - 1.5) if r.adduct == '[M+NH4]+' else (r.precursor_mz - 1.5)
        return bool(((mz < lim) & (it > 0)).sum() >= 1)
    Tp['ok'] = [ok(r) for r in Tp.itertuples()]
    g = Tp.groupby('molecule_id')
    kinds = g.adduct.agg(lambda a: 'NH4_only' if set(a) == {'[M+NH4]+'} else ('WL_only' if set(a) == {'[M-H2O+H]+'} else 'both'))
    rep['ev1_n1p_proxy'] = dict(proxy_spectra=int(len(Tp)), proxy_empty=int((~Tp.ok).sum()),
                                mols_with_valid_proxy=int(g.ok.any().sum()), kinds=kinds.value_counts().to_dict())
    D2 = n1.join(kinds.rename('pkind'))
    rep['ev1_n1p_by_pkind'] = summarize(D2, 'pkind')
    Ff = pd.read_parquet(os.path.join(PR, 'p134/feat/ev1.parquet'), columns=['molecule_id', 'ice_z', 'frag_gap'])
    Ff = Ff[Ff.molecule_id.isin(set(n1.index))]
    gg = Ff.assign(ice=Ff.ice_z.notna(), frag=Ff.frag_gap.notna()).groupby('molecule_id')[['ice', 'frag']].any()
    rep['ev1_n1p_ice_frag_combo'] = {f'ice={a}|frag={b}': int(v) for (a, b), v in gg.value_counts().items()}
    # ---- C の学習の問い (H 1,137 + np 241)
    TT = pd.read_parquet(os.path.join(PR, 'p133/fit/train.parquet'), columns=['qid', 'molecule_id', 'kind', 'y'] + GL_COLS)
    H = TT[TT.kind == 'H']
    Th = pd.read_parquet(os.path.join(PR, 'p096/panels/h/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    mth = mol_type(Th[Th.molecule_id.isin(set(H.molecule_id))])
    Ch = cover(H.assign(formula=None).drop(columns=['formula']))
    Dh = Ch.join(mth)
    assert Dh.mtype.notna().all(), ('[p139 g0] H の問いに spectrum の無い分子', int(Dh.mtype.isna().sum()))
    rep['train_H_by_type'] = summarize(Dh, 'mtype')
    rep['train_H_nq'] = int(H.qid.nunique())
    # 他の kind (HOLDX・e180) は参考
    rep['notes'] = dict(y='p134/feat/ev1.parquet の y (IK14 の key 由来、EV1 で 1/1,568 が公式の key と食い違う)',
                        rr='p137 s1 の X_on = NPX+守り (交差、まとめた C)',
                        ev1_dev1_headroom='N1p / N1x の正解が集合に居る分子を全部 1 位にしたときの D_EV1 の上げ幅 (上限)')
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, 'counts.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
