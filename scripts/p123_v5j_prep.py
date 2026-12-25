"""PROP-123 段 0c (v5_J−) の前処理 (.venv = rdkit 2026.3.3、CPU): lane ごとに再生の BASE 2 本と key の表を作る。
  v5j_<ln>  の BASE = v5 (capture の行 × 9c の ranker → p100_score.order_list、p114_prep.build_base と同じ)。mm2a は p114/base_v5 を写す
  v5jm_<ln> の BASE = e1_J− の窓:
     j_c1np・j_c1x: e1_J− の点の保存物 (p122/e1j/e1j.pkl・p123/e1jx/e1j.pkl) の score を、その行 (rows: formula・pid・key) で order_list に通す
                    (保存の top_idx と全分子一致を assert)。e1 の行が無い分子は空の BASE (p114_prep の capture に無い分子と同じ)
     mm2a_k       : capture の行 (p111 dprime の mm2a) に e1_J− の ranker (p122_e1j と同じ学習を再実行、J-c1np の保存の score を再現することを assert)
  lib_max (枠の LIB_TAU 0.9 の判定) は v5 の capture の値のまま (library の性質で e1 の差し替えの外。e1_J− の行の lib_max との違いは数えて記録)
  keys = p114_prep と同じ型。universe = 2 本の BASE の 60 本 ∪ PC ∪ engine 2 の list (両方の名前に同じ表を置く)
記述 (H13 の材料): e1 の点の分位 (正解の行の raw の点の最大・窓の 1 位の raw の点) を v5 の e1 と e1_J− で
出力: data/processed/p123/v5j/p114/{base_v5,keys}/{v5j,v5jm}_<ln>.pkl・data/processed/p123/v5j/e1q/<ln>.json (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_v5j_prep.py --lane mm2a_0 [--e1j ... --rows ...]
"""
import argparse, json, os, pickle, shutil, sys, time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p123_v5j_spec as VS  # noqa: E402  (p114_spec の差し替え、先に)
import p114_spec as SP  # noqa: E402
import p114_prep as PP  # noqa: E402
import p085_score as S85  # noqa: E402

PR = SP.PR
E1J = {'j_c1np': os.path.join(PR, 'p122/e1j/e1j.pkl'), 'j_c1x': os.path.join(PR, 'p123/e1jx/e1j.pkl')}
ROWS = {'j_c1np': os.path.join(PR, 'p122/e1j/rows_fn_s11/jh_own3d_fix/rows/rows'), 'j_c1x': ''}
RK_JM = os.path.join(VS.V5J, 'e1jm_ranker.pkl')
T0 = time.time()


def log(*a):
    print(f'[p123 v5j prep {time.time()-T0:.0f}s]', *a, flush=True)


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None


def rk_jminus():
    """p122_e1j.main の学習の部分と同じ (J の構造・J-e180 の問いを抜いた e1 の ranker)。保存して使い回す"""
    import lightgbm as lgb
    import p111_score as SC
    if os.path.exists(RK_JM):
        r = pickle.load(open(RK_JM, 'rb'))
        return list(r['features']), [lgb.Booster(model_str=s) for s in r['boosters']]
    import pandas as pd
    import p120_e1h as EH
    import p111_train as TR
    import p122_e1j as J
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=EH.NTH)
    X, y, g, keys = TR.cur_rows(feats)
    Jk = J.j_keys()
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet'))
    QV = QV[QV['drop'] == '']
    drop = set(QV.molecule_id[QV.panel == 'j_e180'].astype(str)) | {str(m) for m, ks in zip(QV.molecule_id, QV.truth_keys) if set(ks) & Jk}
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    tb = pd.read_parquet(os.path.join(TR.P111, 'panels/mm2b_k0/truth.parquet'))
    bJ = set(tb.molecule_id.astype(str)[tb.key.isin(Jk)])
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None and m not in bJ]
    bs, mt = EH.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
    log('e1_J− を学び直した', mt)
    rk = (feats, bs)
    # identity: J-c1np の保存の score を再現
    import p103_s2_p2rk as P2K
    E = pickle.load(open(E1J['j_c1np'], 'rb'))['res']
    recj, met = P2K.F._rows(ROWS['j_c1np'])
    cols = P2K.F._cols_own(met[0]['cols'])
    dmax = 0.0
    for (m, cl), r in recj.items():
        o = E[('j_c1np', m)]
        if o['has']:
            dmax = max(dmax, float(np.abs(SC.predict(r['M'], cols, rk).astype(np.float32) - o['score']).max()))
    log('e1_J− の再学習の identity: J-c1np の保存の score との差の最大', dmax)
    assert dmax < 1e-4, ('e1_J− の再学習が p122 の保存の score を再現しない', dmax)
    pickle.dump(dict(features=feats, boosters=[b.model_to_string() for b in bs], identity_jc1np_max_abs=dmax, meta=mt), open(RK_JM, 'wb'), protocol=4)
    return rk


def base_jm_j(ln, B5, pop, e1j_path, rows_path):
    import p103_s2_p2rk as P2K
    from p100_score import order_list
    E = pickle.load(open(e1j_path, 'rb'))['res']
    recj, _ = P2K.F._rows(rows_path)
    rows = {m: r for (m, cl), r in recj.items()}
    out, st = {}, dict(n_empty=0, n_libmax_diff=0, top_idx_mismatch=0, raw_truth=[], raw_top1=[])
    for m in sorted(B5):
        o = E.get((ln, m))
        if o is None or not o['has']:
            out[m] = ([], [], B5[m][2], [], []); st['n_empty'] += 1
            continue
        r = rows[m]
        assert np.array_equal(np.asarray(r['pid']), np.asarray(o['pid'])) and list(r['key']) == list(o['key']), (ln, m, '行と点の並びが違う')
        sc = np.asarray(o['score'], np.float64)
        idx, scs, forms = order_list(sc, dict(key=o['key'], formula=r['formula'], pid=np.asarray(o['pid'])), pop)
        if list(idx) != [int(x) for x in o['top_idx']]:
            st['top_idx_mismatch'] += 1
        out[m] = ([o['smiles'][i] for i in idx], [o['key'][i] for i in idx], B5[m][2], [float(x) for x in scs], list(forms))
        st['n_libmax_diff'] += int(abs(float(r['lib_max']) - float(B5[m][2])) > 1e-6)
        y = np.asarray(o['y'], bool)
        if y.any():
            st['raw_truth'].append(float(sc[y].max()))
        st['raw_top1'].append(float(sc.max()))
    assert st['top_idx_mismatch'] == 0, (ln, 'order_list が保存の top_idx を再現しない', st['top_idx_mismatch'])
    return out, st


def e1_raw_capture(name, rk, tr):
    """capture の行に ranker を当てた raw の点 (正解の行の最大・窓の最大)"""
    import p111_score as SC
    d = pickle.load(open(SP.spec(name)['capture'], 'rb'))
    mk = SC.mk_factory()
    rt, r1 = [], []
    for m, r in d['mol'].items():
        m = str(m)
        if m not in tr or not len(r['key']):
            continue
        sc = SC.predict(r['M'], d['cols'], rk).astype(np.float64)
        y = np.array([mk(x) == tr[m][0] for x in r['smiles']], bool)
        if y.any():
            rt.append(float(sc[y].max()))
        r1.append(float(sc.max()))
    return d, rt, r1


def keys_table(name, Bs):
    import pandas as pd
    t = pd.read_parquet(os.path.join(SP.spec(name)['comp'], 'truth.parquet'))
    T = {str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)}
    U = {}
    for B in Bs:
        for m, lst in PP.universe(name, B).items():
            U[m] = list(dict.fromkeys(U.get(m, []) + lst))
    assert set(U) <= set(T), (name, len(set(U) - set(T)))
    mids = list(U)
    strs = sorted({s for m in mids for s in U[m]} | {T[m][1] for m in mids})
    C = S85.pmap(S85.comp, strs, 256)
    need = set()
    for m in mids:
        tc = C[T[m][1]]
        cnt = Counter(C[s] for s in U[m])
        need.update(s for s in U[m] if C[s] == tc or cnt[C[s]] > 1)
    K = S85.pmap(S85._mk, sorted(need), 16)
    out = {m: dict(tk=T[m][0], tc=C[T[m][1]], C={s: C[s] for s in U[m]}, K={s: K[s] for s in U[m] if s in K}) for m in mids}
    n_t = sum(any(v == o['tk'] for v in o['K'].values()) for o in out.values())
    return out, dict(n_str=len(strs), n_keyed=len(need), n_truth_in_universe=n_t)


def main():
    import p111_score as SC
    from p100_score import order_list
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--e1j', default='')
    ap.add_argument('--rows', default='')
    a = ap.parse_args()
    ln = a.lane
    n5, nm = 'v5j_' + ln, 'v5jm_' + ln
    for sub in ('base_v5', 'keys'):
        os.makedirs(os.path.join(SP.OUT, sub), exist_ok=True)
    os.makedirs(os.path.join(VS.V5J, 'e1q'), exist_ok=True)
    pop = SC.pop_v1()
    rkj = rk_jminus()
    rk5 = SC.ranker(SP.RANKER_9C)
    import pandas as pd
    t = pd.read_parquet(os.path.join(SP.spec(n5)['comp'], 'truth.parquet'))
    tr = {str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)}
    info = dict(lane=ln)
    if ln in VS.MM2A:
        src = os.path.join(SP.PR, 'p114/base_v5', f'{ln}.pkl')
        B5 = pickle.load(open(src, 'rb'))
        info['v5_base_src'] = os.path.relpath(src, SP.PR)
        d, rt5, r15 = e1_raw_capture(n5, rk5, tr)
        _, rtj, r1j = e1_raw_capture(n5, rkj, tr)
        mol = {str(m): r for m, r in d['mol'].items()}
        Bj, n_empty = {}, 0
        for m in sorted(B5):
            r = mol.get(m)
            if r is None:
                Bj[m] = ([], [], B5[m][2], [], []); n_empty += 1; continue
            s = SC.predict(r['M'], d['cols'], rkj)
            idx, scs, forms = order_list(s, r, pop)
            Bj[m] = ([r['smiles'][i] for i in idx], [r['key'][i] for i in idx], B5[m][2], [float(x) for x in scs], list(forms))
        info['jm'] = dict(n_empty=n_empty)
    else:
        B5, inf5 = PP.build_base(n5)
        info['v5_base'] = inf5
        _, rt5, r15 = e1_raw_capture(n5, rk5, tr)
        Bj, st = base_jm_j(ln, B5, pop, a.e1j or E1J[ln], a.rows or ROWS[ln])
        rtj, r1j = st.pop('raw_truth'), st.pop('raw_top1')
        info['jm'] = st
    assert set(Bj) == set(B5) and sum(len(v[0]) for v in Bj.values()) > 0, (ln, 'e1_J− の BASE が空')
    info['n_mol'] = len(B5)
    info['base_top1_same'] = int(sum(bool(B5[m][0]) and bool(Bj[m][0]) and B5[m][1][0] == Bj[m][1][0] for m in B5))
    pickle.dump(B5, open(os.path.join(SP.OUT, 'base_v5', f'{n5}.pkl'), 'wb'))
    pickle.dump(Bj, open(os.path.join(SP.OUT, 'base_v5', f'{nm}.pkl'), 'wb'))
    K, kinf = keys_table(n5, [B5, Bj])
    for n in (n5, nm):
        pickle.dump(K, open(os.path.join(SP.OUT, 'keys', f'{n}.pkl'), 'wb'))
    info['keys'] = kinf
    e1q = dict(lane=ln, v5=dict(truth_raw_q=q(rt5), top1_raw_q=q(r15), n_truth=len(rt5), n=len(r15)),
               e1_jminus=dict(truth_raw_q=q(rtj), top1_raw_q=q(r1j), n_truth=len(rtj), n=len(r1j),
                              src=('capture の行 × e1_J− の ranker' if ln in VS.MM2A else 'e1_J− の行 (p100_rows --jc1) × e1_J− の ranker')),
               truth_raw_lt1=dict(v5=float(np.mean(np.asarray(rt5) < 1)) if rt5 else None, e1_jminus=float(np.mean(np.asarray(rtj) < 1)) if rtj else None),
               note='raw = ranker の出力 (order_list の z・知名度の前)。v5 の e1 の行は NB の capture (engine 1)、J lane の e1_J− の行は p100_rows の器')
    json.dump(dict(info=info, e1q=e1q), open(os.path.join(VS.V5J, 'e1q', f'{ln}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(info, ensure_ascii=False, default=float))
    log('e1q', json.dumps(e1q, ensure_ascii=False))
    log('DONE')


if __name__ == '__main__':
    main()
