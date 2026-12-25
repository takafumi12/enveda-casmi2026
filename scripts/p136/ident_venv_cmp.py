"""PROP-136 S3-3 の前の確かめ (20 人目): ident の list の違い (NB と hinj_m --ident s の 2 位以下、199/400 一致) の出どころ。
NB (smoke_a、本番の Kaggle と同じ) は engine 1 を .venv_fwd (rdkit 2025.03.6・torch 2.6) で回す。hinj_m (S3-1 の R_m の窓) は
.venv_p136 (rdkit 2026.03.3・torch 2.14) で回した。同じ器を .venv_fwd で回した窓 (e180_400_ident_s_fwd) と並べ、
(1) NB の base_keys との list の一致 (fwd・p136 の 2 つ) (2) fwd と p136 の候補ごとの特徴を列ごとに (δ の C の e1 の 126 列に入る列か)
(3) 同じ venv の回し直し (e180_400_ident_s_rr、12 問い) の揺れ を出す。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/ident_venv_cmp.py
"""
import json, os, pickle, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import e1_up1_m as EM  # noqa: E402

COLS_JSON = os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')


def fam_of(c):
    return c.split('__')[0] if '__' in c else 'engine'


def lists(R, cols, rk, pop, order_list):
    out = {}
    for q, (_, ks, pid, M, smi) in R.items():
        s = np.asarray(EM.predict(M, cols, rk), np.float64)
        idx, _, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        out[q] = [ks[j] for j in idx]
    return out


def align(ka, pa, kb, pb):
    """候補を (key, pool か生成か) で 1 対 1 に (重複は最初の行)"""
    ia = {}
    for i, (k, p) in enumerate(zip(ka, pa)):
        ia.setdefault((k, p >= 0), i)
    ib = {}
    for i, (k, p) in enumerate(zip(kb, pb)):
        ib.setdefault((k, p >= 0), i)
    com = [t for t in ia if t in ib]
    return np.array([ia[t] for t in com], np.int64), np.array([ib[t] for t in com], np.int64), len(ia), len(ib)


def main():
    import p111_score as SC
    from p100_score import order_list
    pop = SC.pop_v1()
    rk = EM.ranker(EM.RK_S)
    bk = pickle.load(open(os.path.join(EM.P136, 'smoke_a/e180_400/kroot/kaggle/working/p121/base_keys.pkl'), 'rb'))
    E1 = [c[4:] for c in json.load(open(COLS_JSON))['features'] if c.startswith('e1__')]
    res = {}
    Rs = {}
    for tag, d in (('p136', 'venv_p136/e180_400_ident_s'), ('fwd', 'e180_400_ident_s_fwd')):
        R, cols, metas = EM.recs(d)
        Rs[tag] = (R, cols)
        L = lists(R, cols, rk, pop, order_list)
        n = sum(1 for q in L if bk.get(q))
        res[f'list_vs_nb_{tag}'] = dict(n=n, top1=sum(L[q][:1] == bk[q][:1] for q in L if bk.get(q)),
                                        full=sum(L[q] == bk[q] for q in L if bk.get(q)),
                                        top25_set=sum(set(L[q][:25]) == set(bk[q][:25]) for q in L if bk.get(q)),
                                        rdkit=sorted({m.get('rdkit', '2026.03.3 (meta 無し、.venv_p136)') for m in metas}))
    (Ra, ca), (Rb, cb) = Rs['p136'], Rs['fwd']
    assert ca == cb, '列の並びが違う'
    cols = ca
    miss = [c for c in E1 if c not in cols]
    assert not miss, ('e1 の列が窓に無い', miss[:5])
    # 候補の集合の違い
    nset = dict(q=0, same_keys=0, a_only=0, b_only=0)
    dmax = np.zeros(len(cols)); ndiff = np.zeros(len(cols)); nrow = 0; qdiff = np.zeros(len(cols))
    for q in Rb:
        if q not in Ra:
            continue
        _, ka, pa, Ma, _ = Ra[q]; _, kb, pb, Mb, _ = Rb[q]
        nset['q'] += 1
        ia, ib, na, nb = align(ka, np.asarray(pa), kb, np.asarray(pb))
        nset['same_keys'] += int(len(ia) == na == nb)
        nset['a_only'] += na - len(ia); nset['b_only'] += nb - len(ib)
        A = Ma[ia].astype(np.float64); B = Mb[ib].astype(np.float64)
        d = np.abs(A - B); both_nan = np.isnan(A) & np.isnan(B); d[both_nan] = 0; d[np.isnan(d)] = np.inf
        tol = 1e-5 * np.maximum(1.0, np.abs(A))
        big = d > tol
        dmax = np.maximum(dmax, d.max(0) if len(d) else 0); ndiff += big.sum(0); qdiff += big.any(0); nrow += len(d)
    res['cand_set'] = nset
    per = []
    for j, c in enumerate(cols):
        per.append(dict(col=c, fam=fam_of(c), in_e1=c in E1, max_abs=float(dmax[j]), frac_rows=float(ndiff[j] / max(nrow, 1)),
                        n_q=int(qdiff[j])))
    fam = defaultdict(lambda: dict(n_cols=0, n_cols_diff=0, n_e1_cols=0, n_e1_cols_diff=0, max_frac_rows=0.0))
    for p in per:
        f = fam[p['fam']]; f['n_cols'] += 1; dif = p['frac_rows'] > 0
        f['n_cols_diff'] += int(dif); f['n_e1_cols'] += int(p['in_e1']); f['n_e1_cols_diff'] += int(dif and p['in_e1'])
        f['max_frac_rows'] = max(f['max_frac_rows'], p['frac_rows'])
    res['n_rows_aligned'] = nrow
    res['by_family'] = dict(fam)
    res['e1_cols_diff'] = sorted([p for p in per if p['in_e1'] and p['frac_rows'] > 0], key=lambda p: -p['frac_rows'])
    res['non_e1_cols_diff'] = sorted([p for p in per if not p['in_e1'] and p['frac_rows'] > 0], key=lambda p: -p['frac_rows'])[:30]
    # 同じ venv の回し直しの揺れ (12 問い)
    rr = os.path.join(EM.HF, 'e180_400_ident_s_rr')
    if os.path.isdir(rr):
        Rr, cr, _ = EM.recs('e180_400_ident_s_rr')
        assert cr == cols
        dd = np.zeros(len(cols)); nn = 0
        for q in Rr:
            _, ka, pa, Ma, _ = Ra[q]; _, kb, pb, Mb, _ = Rr[q]
            ia, ib, _, _ = align(ka, np.asarray(pa), kb, np.asarray(pb))
            d = np.abs(Ma[ia].astype(np.float64) - Mb[ib]); d[np.isnan(d)] = 0
            dd = np.maximum(dd, d.max(0)); nn += 1
        res['rerun_same_venv'] = dict(n_q=nn, cols_diff={cols[j]: float(dd[j]) for j in np.flatnonzero(dd > 1e-6)})
    out = os.path.join(ROOT, 'experiments/evidence/p136-s3/ident_venv_cmp.json')
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    s = {k: v for k, v in res.items() if k not in ('e1_cols_diff', 'non_e1_cols_diff')}
    print(json.dumps(s, ensure_ascii=False, indent=1))
    print('e1 の列で違う:', len(res['e1_cols_diff']))
    for p in res['e1_cols_diff'][:60]:
        print(f"  {p['col']:45s} frac {p['frac_rows']:.4f} n_q {p['n_q']:3d} max {p['max_abs']:.3g}")
    print('e1 の外の列で違う (上位):')
    for p in res['non_e1_cols_diff'][:20]:
        print(f"  {p['col']:45s} frac {p['frac_rows']:.4f} n_q {p['n_q']:3d} max {p['max_abs']:.3g}")


if __name__ == '__main__':
    main()
