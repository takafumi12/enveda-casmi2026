"""PROP-102 段 2: p102_dcol.py の出力の検査のまとめと記述の数え (.venv、CPU、判定の線には使わない)。

  (1) I5・I4 の数え (data/processed/p102/dcol/check/*.json) を set ごとに合算
  (2) D の view 単独の正解の窓の MRR (engine 1 の候補の中で fzD_rank の順位、p100_diag.view_mrr と同じ式): 保存物 (fe_D) 対 own3d (自前の D)。
      A・B・D の合成 (fzABD_rank) も own3d_fix と feD_fix で (保存物は 0 なので無い)。panel = mb116 (全体・非ペプチド)・e180_400・jnp_c1・行の c1
出力: experiments/evidence/p102-s2-dcol/check.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_dcol_check.py
"""
import glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))
sys.path.insert(0, os.path.join(WT, 'src')); sys.path.insert(0, HERE)
P100 = os.path.join(MAIN, 'processed/p100'); DC = os.path.join(MAIN, 'processed/p102/dcol')
EV = os.path.join(WT, 'experiments/evidence/p102-s2-dcol')
TRUTH = {'e180_400': 'processed/p033/panels/e180_400/truth.parquet', 'mb116': 'processed/p033/panels/mb116/truth.parquet',
         'jnp_c1': 'processed/p093/diag/jnp_c1/comp/truth.parquet'}
SRC = {'orig': lambda s: os.path.join(P100, 'rows/own/rows' if s == 'rows' else f'eval/own/{s}')}
for v in ('own3d', 'own3d_fix', 'feD_fix'):
    SRC[v] = (lambda v_: lambda s: os.path.join(DC, v_, 'rows/rows' if s == 'rows' else f'eval/{s}'))(v)


def load(d):
    rec, cols = {}, None
    fs = sorted(glob.glob(os.path.join(d, 'c*of*.pkl')))
    assert fs, d
    for f in fs:
        x = pickle.load(open(f, 'rb'))
        rec.update(x['rec']); cols = x['meta']['cols']
    return rec, cols


def rr_of(M, j, y):
    r = M[:, j].astype(np.float64)
    return 1.0 / (np.rint(r[y].min() * (len(y) - 1)) + 1)


def main():
    from casmi.metric import metric_key
    out = {'checks': {}}
    for s in ('mb116', 'e180_400', 'jnp_c1', 'rows'):
        C = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DC, 'check', f'{s}_c*.json')))]
        assert C, s
        agg = {k: sum(c[k] for c in C) for k in ('groups', 'queries', 'cand', 'gen', 'gen_fp_none', 'd_zero_own', 'd_zero_feD', 'const_own', 'const_feD')}
        agg['files'] = len(C); agg['i5_ok_all'] = all(c['i5_ok'] for c in C)
        agg['maxdiff_max'] = max(max(c['maxdiff'].values()) for c in C)
        agg['nbad_sum'] = sum(sum(c['nbad'].values()) for c in C)
        agg['own_minus_feD_mean_abs'] = {k: round(float(np.mean([c['own_minus_feD_mean_abs'][k] for c in C])), 5) for k in C[0]['own_minus_feD_mean_abs']}
        out['checks'][s] = agg
        print(s, json.dumps(agg), flush=True)
    kc = pickle.load(open(os.path.join(P100, 'mkey_cache.pkl'), 'rb'))
    mk = lambda x: kc[x] if x in kc else metric_key(x)
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet')).drop_duplicates('molecule_id')
    pep = {str(m): bool(p) for m, p in zip(PM.molecule_id, PM.pep)}
    Y, _ = pickle.load(open(os.path.join(P100, 'labels_own.pkl'), 'rb'))
    views = {}
    for s in ('mb116', 'e180_400', 'jnp_c1', 'rows'):
        if s != 'rows':
            T = pd.read_parquet(os.path.join(MAIN, TRUTH[s]))
            tk = {str(m): metric_key(x) for m, x in zip(T.molecule_id, T.smiles)}
        res = {}
        for v, fn in SRC.items():
            rec, cols = load(fn(s))
            jD = cols.index('model_views__fzD_rank'); jE = cols.index('model_views__fzABD_rank')   # index = 最初の位置 (RK)
            rr = {'D': [], 'ABD': [], 'D_nonpep': []}
            for k, r in rec.items():
                if s == 'rows':
                    if k[1] != 'c1':
                        continue
                    y = np.asarray(Y[k], bool)
                else:
                    y = np.array([mk(x) == tk[k[0]] for x in r['smiles']], bool)
                if not y.any() or len(y) < 2:
                    continue
                rr['D'].append(rr_of(r['M'], jD, y))
                if v != 'orig':                                   # orig の ABD は全部 0 (全候補同順位 → 順位 1 に見える) なので数えない
                    rr['ABD'].append(rr_of(r['M'], jE, y))
                if s == 'mb116' and not pep[k[0]]:
                    rr['D_nonpep'].append(rr_of(r['M'], jD, y))
            res[v] = {kk: dict(n=len(x), mrr=round(float(np.mean(x)), 4)) for kk, x in rr.items() if x}
            print(s, v, json.dumps(res[v]), flush=True)
        views[s] = res
    out['view_mrr'] = views
    out['note'] = ('view_mrr = engine 1 の候補の中での view 単独の正解の順位 (rank_norm から 1 + 上の数、p100_diag.view_mrr と同じ)。'
                   'orig = PROP-100 の保存物 (D = fe_D、ABD は配線の欠けで 0 → 全候補同順位)。行は c1 の group だけ。判定の線には使わない')
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'check.json'), 'w'), indent=1, ensure_ascii=False)
    print('[dcol_check] DONE', flush=True)


if __name__ == '__main__':
    main()
