"""PROP-103 段 2 腕 P1: engine 1 と枠の pool を pool_v1 に替え、D・ranker は δ の測る版 own3d_fix のままの list と jnp_c1 の capture。

入力: data/processed/p103/s2/p1/rows_fn/jh_own3d_fix/eval/<panel>/c*of*.pkl
      (engine 1 = 資産の木 assets_v1 の eval → p102_dcol.py (P103_DCOL_*) で D7 を自前の D に → p102_s1_rows_fn.py (P103_CODE・P103_POOL)
       で fragnet 14 列を PROP-102 の jh の表 + pool_v1 の rec に)
ranker = data/processed/p102/rankers/own3d_fix.pkl (学び直さない)、知名度 = tables_v1/pop の pool_lsid + pool_lpmid (2 回目の pass)
stage lists (.venv): 採点と並べ方は p102_s3.stage_lists と同じ (p100_score.order_list)。
    identity: 同じ関数で base (data/processed/p102/rows_fn/jh_own3d_fix/eval・元の知名度) を採点すると p102 lists/own3d_fix と全分子一致
    → data/processed/p103/s2/p1/lists/<panel>.json、evidence experiments/evidence/p103-s2/p1_lists.json (動いた分子の数)
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を P1 の list に差す (p102_s3.stage_capture と同じ mk)
    identity: own3d_fix の list から作った BASE = p102/c1/own3d_fix_capture.pkl の BASE → data/processed/p103/s2/p1/c1/p1_capture.pkl
usage:
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1lists.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s2_p1lists.py --stage capture
"""
import argparse, json, os, pickle, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_s3 as S3  # noqa: E402

F, MAIN, P102 = S3.F, S3.MAIN, S3.P102
D = os.path.join(MAIN, 'processed/p103/s2')
SRC = os.path.join(D, 'p1/rows_fn/jh_own3d_fix/eval')
BASE_SRC = os.path.join(P102, 'rows_fn/jh_own3d_fix/eval')
POP = os.path.join(D, 'tables_v1/pop')
OUT = os.path.join(D, 'p1')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')
ARM = 'own3d_fix'


def score_lists(dirp, d, B, pop, nth):
    import p100_score as PS
    rec, cols = F._eval(dirp)
    pos = {c: i for i, c in enumerate(F._cols_own(cols))}
    L = {}
    for m, r in rec.items():
        X = r['M'][:, [pos[f] for f in d['features']]]
        sc = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B], 0)
        idx, scs, forms = PS.order_list(sc, r, pop)
        L[m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx], lib_max=r['lib_max'], scs=scs, forms=forms)
    return L


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import p100_score as PS
    import pandas as pd
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop0 = PS.pop_arr()
    pop1 = np.load(os.path.join(POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP, 'pool_lpmid.npy')).astype(np.float64)
    n1 = len(pd.read_parquet(os.path.join(D, 'tables_v1/pool/pool_meta.parquet'), columns=['pid']))
    assert len(pop1) == n1 and len(pop0) != n1, (len(pop1), n1, len(pop0))           # I3: 知名度の行数 = pool_v1 の行数
    d = pickle.load(open(os.path.join(P102, 'rankers', f'{ARM}.pkl'), 'rb'))
    B = [lgb.Booster(model_str=s) for s in d['boosters']]
    out = dict(arm='P1', ranker=f'p102/rankers/{ARM}.pkl', pop=os.path.relpath(POP, MAIN), identity={}, moved={})
    os.makedirs(os.path.join(OUT, 'lists'), exist_ok=True)
    for panel in S3.PANELS:
        L0 = json.load(open(os.path.join(P102, 'lists', ARM, f'{panel}.json')))
        Lb = score_lists(os.path.join(BASE_SRC, panel), d, B, pop0, nth)
        mis = [m for m in L0 if L0[m]['smis'] != Lb[m]['smis'] or L0[m]['keys'] != Lb[m]['keys']]
        out['identity'][panel] = dict(n=len(L0), mismatch=len(mis))
        assert not mis, f'{panel}: 採点の経路が p102 lists/{ARM} を再現しない {len(mis)}'
        La = score_lists(os.path.join(SRC, panel), d, B, pop1, nth)
        assert set(La) == set(L0), panel
        mv = dict(top25_keys_changed=sum(La[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                  top25_keyset_changed=sum(set(La[m]['keys'][:25]) != set(L0[m]['keys'][:25]) for m in L0),
                  top1_changed=sum(La[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0), n=len(L0))
        assert mv['top25_keys_changed'] > 0, f'{panel}: P1 の list が base と 1 分子も違わない (配線)'
        out['moved'][panel] = mv
        json.dump(La, open(os.path.join(OUT, 'lists', f'{panel}.json'), 'w'))
        print('[p1 lists]', panel, out['identity'][panel], mv, flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'p1_lists.json'), 'w'), indent=1, ensure_ascii=False)


def stage_capture():
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    Dc = pickle.load(open(os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl'), 'rb'))
    B0 = Dc['names']['BASE']

    def mk(Lpath):
        L = json.load(open(Lpath))
        return {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms']))
                for m in B0}
    nz = lambda t: [list(x) if isinstance(x, (list, tuple)) else x for x in t]  # noqa: E731
    ref = pickle.load(open(os.path.join(P102, 'c1', f'{ARM}_capture.pkl'), 'rb'))['names']['BASE']
    b = mk(os.path.join(P102, 'lists', ARM, 'jnp_c1.json'))
    mis = [m for m in B0 if nz(b[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が {ARM}_capture を再現しない {len(mis)}'
    D2 = dict(Dc, names=dict(Dc['names']))
    D2['names']['BASE'] = mk(os.path.join(OUT, 'lists', 'jnp_c1.json'))
    ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
    assert ch > 0, 'P1 の上位 25 本が own3d_fix と 1 分子も違わない (配線)'
    os.makedirs(os.path.join(OUT, 'c1'), exist_ok=True)
    pickle.dump(D2, open(os.path.join(OUT, 'c1', 'p1_capture.pkl'), 'wb'), protocol=4)
    o = json.load(open(os.path.join(EV, 'p1_lists.json')))
    o['capture'] = dict(n=len(B0), identity_vs_own3d_fix_capture=0, top25_changed=int(ch))
    json.dump(o, open(os.path.join(EV, 'p1_lists.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'[p1 capture] 書いた (own3d_fix と上位 25 本が違う分子 {ch}/{len(B0)})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['lists', 'capture'])
    a = ap.parse_args()
    {'lists': stage_lists, 'capture': stage_capture}[a.stage]()
