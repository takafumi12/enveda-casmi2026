"""PROP-130 smoke の W の切り分け (.venv、CPU)。rest_0 の W は ctab の lib (4 行)・lib_rank (4 行) が基準 (p128 の smoke) と違って落ちた。
差が答えに届くかを見る: NB の ctab (p130) の lib・lib_rank を基準の run の値に差し替えた表と元の表に δ_J の 8 本を当て、
p128_identity.b2_run と同じ並べ方 (ranked_table → guard(θ) / guard(0) → cut) で list を作り、2 つの list が全分子で一致するかを数える。
あわせて差の行の lib の大きさ (PROP-125 W3a の「両方の lib < 1e-9 の行の lib_rank は許す」の型に入るか) を出す。
出力: experiments/evidence/p130-smoke/wdiag.json (分子 id を含まない要約)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p130_wdiag.py [--runs rest_0 ...]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import p130_identity as P  # noqa: E402  (I の大域を p130 に束縛し直す)

I = P.I


def lists_of(T, B, FJ):
    import numpy as np
    import pandas as pd
    import c127
    X = T[FJ['feats']]
    sb = np.vstack([b.predict(X) for b in B]).mean(0); rb = np.vstack([b.predict(X, raw_score=True) for b in B]).mean(0)
    D = pd.DataFrame(dict(m=T.molecule_id.astype(str).values, s=sb, r=rb, a=T.A_a_rank.values, k=T.mkey.fillna('#' + T.key.astype(str)).values,
                          e1top=(T.e1_rank == 1).values, smiles=T.smiles.values, _row=np.arange(len(T))))
    R = c127.ranked_table(D)
    Gon, _ = c127.guard(R, P.THETA_ON); Goff, _ = c127.guard(R, 0.0)
    lst = lambda G: {str(k): list(g.smiles.values) for k, g in c127.cut(G).groupby('m', sort=False)}  # noqa: E731
    return dict(on=lst(Gon), off=lst(Goff)), sb, rb


def one(run, B, FJ):
    import numpy as np
    import pandas as pd
    W = I.wk(run); Wb = os.path.join(P.BASE[run], 'kroot/kaggle/working')
    T = pd.read_parquet(os.path.join(W, 'p128/ctab.parquet')); Tb = pd.read_parquet(os.path.join(Wb, 'p128/ctab.parquet'))
    assert len(T) == len(Tb) and len(T) > 0
    cols = P.ID_COLS + [c for c in FJ['feats'] if c not in P.ID_COLS]
    ne = P.eq_frame(T, Tb, cols)
    assert set(ne) <= {'lib', 'lib_rank'}, ('lib・lib_rank 以外の列も違う', ne)
    a, b = T.lib.values.astype(np.float64), Tb.lib.values.astype(np.float64)
    lib_ne = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    lr_ne = T.lib_rank.values != Tb.lib_rank.values
    out = dict(col_ne=ne, lib_ne_rows=int(lib_ne.sum()), lib_rank_ne_rows=int(lr_ne.sum()),
               lib_ne_max_abs=float(np.abs(a - b)[lib_ne].max()) if lib_ne.any() else 0.0,
               lib_ne_max_val=float(np.maximum(a, b)[lib_ne].max()) if lib_ne.any() else 0.0,
               lib_rank_rows_both_lib_lt_1e9=int((lr_ne & (a < 1e-9) & (b < 1e-9)).sum()),
               lib_rank_max_abs=int(np.abs(T.lib_rank.values.astype(int) - Tb.lib_rank.values.astype(int))[lr_ne].max()) if lr_ne.any() else 0,
               mols_touched=int(T.molecule_id[lib_ne | lr_ne].nunique()))
    T2 = T.copy(); T2['lib'] = Tb['lib'].values; T2['lib_rank'] = Tb['lib_rank'].values
    assert not P.eq_frame(T2, Tb, cols)
    L1, s1, r1 = lists_of(T, B, FJ); L2, s2, r2 = lists_of(T2, B, FJ)
    rows = lib_ne | lr_ne
    out['s_max_abs_diff'] = float(np.abs(s1 - s2).max()); out['r_max_abs_diff'] = float(np.abs(r1 - r2).max())
    out['s_diff_rows'] = int((s1 != s2).sum()); out['s_diff_rows_outside_touched'] = int(((s1 != s2) & ~rows).sum())
    for nm in ('on', 'off'):
        out[f'list_{nm}_mismatch'] = sum(1 for k in set(L1[nm]) | set(L2[nm]) if L1[nm].get(k) != L2[nm].get(k))
    NBL = json.load(open(os.path.join(W, 'p128/lists.json')))
    out['nb_on_eq_rebuilt_c128'] = None   # NB の lists.json は fill_short の後なので比べない (B2 で通過済み)
    out['answer_same_if_base_lib'] = bool(out['list_on_mismatch'] == 0 and out['list_off_mismatch'] == 0)
    out['n_mol'] = len(NBL['on'])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='+', default=['rest_0'])
    a = ap.parse_args()
    B, FJ = P.boosters()[:2]
    rep = dict(note='rest_0 の W の切り分け: 差の列を基準の値に差し替えて δ_J の C の list (guard on/off、fill_short の前) が変わるか', runs={})
    for run in a.runs:
        rep['runs'][run] = one(run, B, FJ)
        print('[p130 wdiag]', run, json.dumps(rep['runs'][run], ensure_ascii=False))
    json.dump(rep, open(os.path.join(P.EV, 'wdiag.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
