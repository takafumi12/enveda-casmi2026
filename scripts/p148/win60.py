"""PROP-148 段 0: R_m の engine 1 の 60 の窓を全部書き出す (表に写った行だけでは raw の順の位置が数えられない、設計レビュー V8/B3)。

scripts/p136/e1_up1_m.py の stage_wlanes / stage_wh と同じ窓・同じ ranker (ev1 と守りの組 = ranker_m の 4 本平均、
h・h_c1 = 塊の OOF ranker_m_f{k}) で p100_score.order_list の上位 60 を作り、key で重複除去した 60 項目を
(molecule_id・pos60 (窓の中の順 = e1_rank)・mkey・e1_raw) で data/processed/p148/win60/<lane>.parquet に書く。
identity: 書き出した窓を window_w と同じく mkey の先頭で表の行に付けると、保存の p136/e1_up1_m/<lane>_w.parquet と
e1_raw・e1_rank が全行一致 (欠けの位置も)。
usage: PYTHONHASHSEED=0 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p148/win60.py [--lanes ev1,h,...]
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import e1_up1_m as M1  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p148/win60')
EVD = os.path.join(ROOT, 'experiments/evidence/p148-s0')
LANES = ['ev1', 'h', 'h_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400']
T0 = time.time()


def log(*a):
    print(f'[p148 win60 {time.time()-T0:.0f}s]', *a, flush=True)


def window60(R, score_fn, pop):
    from p100_score import order_list
    from p120_feat import mkeys
    rows = []
    for m, (_, ks, pid, M, smi) in R.items():
        if not len(ks):
            continue
        s = score_fn(m, M)
        if s is None:
            continue
        s = np.asarray(s, np.float64)
        idx, _, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        for i, j in enumerate(idx):
            rows.append((m, i + 1, smi[j], float(s[j]), ks[j]))
    W = pd.DataFrame(rows, columns=['molecule_id', 'pos60', 'smiles', 'e1_raw', 'ekey'])
    W['mkey'] = pd.Series(mkeys(W.smiles.tolist()) if len(W) else [], dtype=object)
    W['molecule_id'] = W.molecule_id.astype(str)
    return W.drop(columns='smiles')


def ident(l, T, W):
    """window_w と同じ付け方 (mkey の欠けを落とし、mkey の先頭) で表に付け、保存の窓と比べる"""
    E = W.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    T2 = T[['molecule_id', 'key', 'mkey']].copy(); T2['molecule_id'] = T2.molecule_id.astype(str)
    O = T2.merge(E[['molecule_id', 'mkey', 'e1_raw', 'pos60']], on=['molecule_id', 'mkey'], how='left')
    assert len(O) == len(T2) and (O.key.values == T2.key.values).all()
    S = pd.read_parquet(os.path.join(PR, 'p136/e1_up1_m', f'{l}_w.parquet'))
    assert (S.key.values == O.key.values).all() and (S.molecule_id.astype(str).values == O.molecule_id.values).all(), (l, '行の並びが違う')
    na_s, na_o = S.e1_raw.isna().values, O.e1_raw.isna().values
    same_na = bool((na_s == na_o).all())
    k = ~na_s & ~na_o
    d_raw = float(np.abs(S.e1_raw.values[k] - O.e1_raw.values[k]).max()) if k.any() else 0.0
    same_rank = bool((S.e1_rank.values[k] == O.pos60.values[k]).all())
    res = dict(rows=int(len(O)), on_table=int((~na_o).sum()), same_na=same_na, max_abs_d_raw=d_raw, same_rank=same_rank)
    assert same_na and d_raw < 1e-9 and same_rank, (l, '書き出した窓が保存の窓と違う', res)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--lanes', default=','.join(LANES)); a = ap.parse_args()
    import p111_score as SC
    import e1_up1 as E
    pop = SC.pop_v1()
    rk = M1.ranker(M1.RK_M)
    fold = None; rks = None
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    rep = {}
    for l in a.lanes.split(','):
        out = os.path.join(OUT, f'{l}.parquet')
        assert not os.path.exists(out), f'{out} が既にある (上書きしない)'
        T = E.feat(l, False)
        if l in ('h', 'h_c1'):
            if fold is None:
                fold = M1.h_fold(); rks = {k: M1.ranker(M1.OOF.format(k)) for k in range(5)}
            R, cols, _ = M1.recs('h_up1_e1w', lane=l)
            W = window60(R, lambda m, M: M1.predict(M, cols, rks[fold[m]]), pop)
        else:
            R, cols, _ = M1.recs(f'{l}_up1_e1w')
            want = set(T.molecule_id.astype(str).unique())
            R = {m: v for m, v in R.items() if str(m) in want}
            W = window60(R, lambda m, M: M1.predict(M, cols, rk), pop)
        assert len(W) and W.e1_raw.notna().all(), (l, '窓が空')
        rep[l] = dict(mols=int(W.molecule_id.nunique()), items=int(len(W)),
                      items_per_mol_q=[float(x) for x in W.groupby('molecule_id').size().quantile([0, .5, 1])],
                      mkey_na=int(W.mkey.isna().sum()), ident=ident(l, T, W))
        W.to_parquet(out, index=False)
        log(l, json.dumps(rep[l], ensure_ascii=False))
    pj = os.path.join(EVD, 'win60.json')
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    old.update(rep)
    json.dump(old, open(pj, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
