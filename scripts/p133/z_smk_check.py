"""PROP-133 段 1 の smoke の照らし (.venv_fwd、CPU 数秒)。
(1) smoke の hinj (p133/smk/hfeat/hx_up1/c0of1.pkl、候補 = feat120 の行) と K6 の hinj (p133/k6/hfeat/hx_up1_k6/c0of1.pkl、候補 = smi の行) を
    (問い, key) で突き合わせ、M の差・ok・key の集合
(2) smoke の 150 列の表 (p133/smk/feat/hx.parquet): 行・分子・δ の 150 列が在る・e1_ok・正解の行
→ experiments/evidence/p133-s1/smoke/check.json
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s1/smoke')


def main():
    os.makedirs(EV, exist_ok=True)
    a = pickle.load(open(os.path.join(P, 'smk/hfeat/hx_up1/c0of1.pkl'), 'rb'))
    b = pickle.load(open(os.path.join(P, 'k6/hfeat/hx_up1_k6/c0of1.pkl'), 'rb'))
    assert a['meta']['cols'] == b['meta']['cols']
    cols = a['meta']['cols']
    # 候補の並びが違う (K6 = smi の順、本走 = feat120 の順 = A_a_rank の順で H・EV1 の表と同じ) ので、同じ値の候補の間の順位の列は並びで変わる。
    # 順位の列 (RANK: 元の値の列) は問いの中の値の多重集合と、差の出た候補の元の値が同点であることで照らす。他の列は GPU の float の線 1e-4 で
    RANK = {'sf_rank': 'sf_int', 'lib_max_rank': 'lib_max', 'mass_ppm_rank': 'mass_ppm', 'fr_rank': 'fr_int'}
    jr = [cols.index(c) for c in RANK]
    jo = [j for j in range(len(cols)) if j not in jr and not cols[j].endswith('_rank')]
    jor = [j for j in range(len(cols)) if j not in jr and cols[j].endswith('_rank')]
    rows, mx, mxr = {}, 0.0, 0.0
    for q in sorted(set(a['rec']) | set(b['rec'])):
        ra, rb = a['rec'].get(q), b['rec'].get(q)
        if ra is None or rb is None:
            rows[q] = dict(only='smk' if rb is None else 'k6'); continue
        ka = {k: i for i, k in enumerate(ra['key'])}; kb = {k: i for i, k in enumerate(rb['key'])}
        com = sorted(set(ka) & set(kb))
        A = np.asarray(ra['M'][[ka[k] for k in com]], np.float64); B = np.asarray(rb['M'][[kb[k] for k in com]], np.float64)
        D = np.abs(A - B); D[np.isnan(A) & np.isnan(B)] = 0.0
        d_o = float(np.nanmax(D[:, jo])) if com else None
        d_or = float(np.nanmax(D[:, jor])) if com and jor else 0.0
        mx = max(mx, d_o or 0.0); mxr = max(mxr, d_or)
        rk = {}
        for c, base in RANK.items():
            j, jb = cols.index(c), cols.index(base)
            ms = bool(np.allclose(np.sort(A[:, j]), np.sort(B[:, j]), atol=1e-6, equal_nan=True))
            moved = np.flatnonzero(D[:, j] > 1e-6)
            # 差の出た候補は、元の値が同じ (1e-4 の内) 別の候補が居る = 同点の中の並び
            tied = all(((np.abs(A[:, jb] - A[i, jb]) < 1e-4).sum() >= 2) or np.isnan(A[i, jb]) for i in moved)
            rk[c] = dict(multiset_eq=ms, moved=int(len(moved)), moved_all_tied=bool(tied))
        rows[q] = dict(n_smk=len(ka), n_k6=len(kb), n_common=len(com), other_max_abs=d_o, other_rank_max_abs=d_or, rank=rk)
    T = pd.read_parquet(os.path.join(P, 'smk/feat/hx.parquet'))
    FE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))['arms']['delta']['feats']
    tab = dict(rows=len(T), mols=int(T.molecule_id.nunique()), lack=[c for c in FE if c not in T.columns],
               e1_ok=float(T.e1_ok.mean()), truth_rows=int(T.y.sum()), truth_e1_ok=int((T.y & T.e1_ok).sum()),
               allnan_feats=[c for c in FE if T[c].isna().all()])
    rk_ok = all(v['multiset_eq'] and v['moved_all_tied'] for r in rows.values() if 'rank' in r for v in r['rank'].values())
    ok = (all('only' not in r and r['n_smk'] == r['n_k6'] == r['n_common'] for r in rows.values()) and mx <= 1e-4 and mxr <= 0.02 and rk_ok
          and not tab['lack'] and tab['mols'] == 20 and tab['truth_e1_ok'] == tab['truth_rows'])
    rep = dict(prop='PROP-133', stage='段 1 feat_chain の smoke (K6 の 20 問い)',
               hinj_vs_k6=dict(other_max_abs=mx, other_rank_max_abs=mxr, rank_tie_ok=rk_ok,
                               line='順位以外の列 ≤ 1e-4 (GPU の float)・他の順位の列 ≤ 0.02 (float の揺れで同点が入れ替わる分)・4 つの順位の列は多重集合が同じ ∧ 動いた候補は同点', rows=rows),
               table=tab, ok=bool(ok))
    json.dump(rep, open(os.path.join(EV, 'check.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(ok=ok, other_max_abs=mx, other_rank_max_abs=mxr, rank_tie_ok=rk_ok, table=tab), ensure_ascii=False, default=float)[:3000])


if __name__ == '__main__':
    sys.exit(main())
