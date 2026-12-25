"""PROP-111 の採点 (.venv、rdkit 2026.3.3、CPU)。
--stage g1 (段 1): δ′ の e1 (BASE、60 本、知名度 μ 0.15 の後) を MM2-A・tims300 で採点し、PROP-110 の P・δ の e1 (同じ comp dir) と paired で比べる。
   identity (a) (A の全分子): capture の行列 M に δ′ の ranker (aa48ddfb) を当てた点 = NB の点、order_list (cell 10 と同じ並べ方、pool_v1 の知名度) の
   60 本の key と smiles = NB の BASE。S1 (点: A の δ′ − P > −0.02 かつ CHNO > −0.03 → 止める)・S2 (cov60 < 0.9 か空の分子 > 0 → 止める) を p111-rule どおりに。
   RR@60 = metric key で重複除去した 60 本の中の正解の順位の逆数 (p110_score.rr)。bootstrap は兄弟の塊単位 10,000 (p110_score.boot)
出力: experiments/evidence/p111-g1/g1.json (集計)・data/processed/p111/g1_per_molecule.parquet (git 外)
終了コード: 0 = S1 通過 / 10 = S1 で止まる (chain は B を走らせない) / それ以外 = 配線の失敗 (S2・identity)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p111_score.py --stage g1
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
from p100_score import order_list  # noqa: E402
from p110_score import rr, boot  # noqa: E402

P110 = os.path.join(MAIN, 'processed/p110'); P111 = os.path.join(MAIN, 'processed/p111')
EV = os.path.join(ROOT, 'experiments/evidence/p111-g1'); os.makedirs(EV, exist_ok=True)
AS = os.path.join(MAIN, 'processed/kaggle_assets')
RK = os.path.join(AS, 'casmi26-p103-own/p103_p2nodv_s11.pkl')


def pop_v1():
    d = os.path.join(AS, 'casmi26-p103-assets/casmi26-pubchem-popularity-prior')
    return np.load(os.path.join(d, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(d, 'pool_lpmid.npy')).astype(np.float64)


def feats111(panel, eng='dprime'):
    p = os.path.join(P111, 'e1', eng, panel, 'kroot/kaggle/working/p111_feats.pkl')
    assert os.path.exists(p), p
    d = pickle.load(open(p, 'rb'))
    assert len(d['BASE']) == d['n_mol'] and len(d['mol']) > 0 and d['n_rank_calls'] == len(d['mol']), panel
    assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb')
    return d


def feats110(eng, panel):
    p = os.path.join(P110, 'e1', eng, panel, 'kroot/kaggle/working/p110_feats.pkl')
    d = pickle.load(open(p, 'rb'))
    assert len(d['BASE']) == d['n_mol']
    return d


def ranker(path=RK):
    import lightgbm as lgb
    r = pickle.load(open(path, 'rb'))
    return list(r['features']), [lgb.Booster(model_str=s) for s in r['boosters']]


def predict(M, cols, rk):
    f, bs = rk
    pos = {c: i for i, c in enumerate(cols)}
    X = np.ascontiguousarray(M[:, [pos[c] for c in f]], dtype=np.float32)
    return np.mean([b.predict(X, num_threads=4) for b in bs], 0)


def identity_a(d, rk, pop):
    """capture の M に ranker を当てて BASE を再現するか (全分子)"""
    bad, mx = [], 0.0
    for m, r in d['mol'].items():
        s = predict(r['M'], d['cols'], rk)
        mx = max(mx, float(np.abs(s - r['score']).max()))
        idx, scs, forms = order_list(s, r, pop)
        b = d['BASE'][m]
        if [r['key'][i] for i in idx] != b['keys'] or [r['smiles'][i] for i in idx] != b['smis']:
            bad.append(m)
    empty_base = [m for m, b in d['BASE'].items() if m not in d['mol'] and len(b['smis'])]
    return dict(n_mol=len(d['mol']), n_mismatch=len(bad), mismatch=bad[:20], score_maxdiff=mx, base_without_capture=len(empty_base),
                pass_=len(bad) == 0 and mx < 1e-9 and not empty_base)


def mk_factory():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def mk(s):
        if s not in kc:
            try:
                kc[s] = metric_key(s)
            except Exception:
                kc[s] = None
        return kc[s]
    return mk


def score_lists(lists, truth, mk):
    tk = dict(zip(truth.molecule_id.astype(str), truth.key))
    rows = []
    for m, t in tk.items():
        r = dict(molecule_id=m)
        for arm, L in lists.items():
            s = L.get(m, {}).get('smis', [])
            r[f'len_{arm}'] = len(s); r[f'rr60_{arm}'] = rr(s, t, mk, 60); r[f'rr25_{arm}'] = rr(s, t, mk, 25)
        rows.append(r)
    return pd.DataFrame(rows)


def dsum(df, a, b, cl):
    d = (df[f'rr60_{b}'] - df[f'rr60_{a}']).values
    return dict(n=len(d), mean=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4), ci_cluster=boot(d, cl), ci_mol=boot(d, None),
                frac_moved=round(float((np.abs(d) > 1e-12).mean()), 3))


def arm_sum(df, arm):
    return dict(rr60=round(float(df[f'rr60_{arm}'].mean()), 4), rr25=round(float(df[f'rr25_{arm}'].mean()), 4),
                top1=round(float((df[f'rr60_{arm}'] == 1).mean()), 4), cov60=round(float((df[f'rr60_{arm}'] > 0).mean()), 4),
                empty=int((df[f'len_{arm}'] == 0).sum()), short60=int((df[f'len_{arm}'] < 60).sum()))


def stage_g1():
    mk = mk_factory(); pop = pop_v1(); rk = ranker()
    dA, dT = feats111('mm2a'), feats111('mm2a_tims300')
    assert dA['instr'] == {'QTOF': sum(dA['instr'].values())} and set(dT['instr']) == {'timsTOF'}, (dA['instr'], dT['instr'])
    idt = dict(mm2a=identity_a(dA, rk, pop), mm2a_tims300=identity_a(dT, rk, pop))
    print('[p111 g1] identity (a)', json.dumps({k: {kk: v[kk] for kk in ('n_mol', 'n_mismatch', 'score_maxdiff', 'pass_')} for k, v in idt.items()}), flush=True)
    lay = pd.read_parquet(os.path.join(P110, 'mm2a_layers.parquet'))
    truth = pd.read_parquet(os.path.join(P110, 'panels/mm2a/truth.parquet'))
    A = score_lists(dict(P=feats110('P', 'mm2a')['BASE'], delta=feats110('delta', 'mm2a')['BASE'], dprime=dA['BASE']), truth, mk)
    A = A.merge(lay, on='molecule_id', how='left'); assert A.cluster.notna().all()
    tT = pd.read_parquet(os.path.join(P110, 'panels/mm2a_tims300/truth.parquet'))
    T = score_lists(dict(dprime_tims=dT['BASE']), tT, mk).merge(A, on='molecule_id', how='left')
    assert len(T) == 300 and T.rr60_dprime.notna().all()
    res = dict(identity_a=idt, n_A=len(A))
    res['arms_A'] = {a: arm_sum(A, a) for a in ('P', 'delta', 'dprime')}
    lays = {'all': A, 'CHNO': A[A.elem == 'CHNO'], 'halo_S_P': A[A.elem != 'CHNO']}
    res['dprime_minus_P'] = {k: dsum(v, 'P', 'dprime', v.cluster.values) for k, v in lays.items()}
    res['dprime_minus_delta'] = {k: dsum(v, 'delta', 'dprime', v.cluster.values) for k, v in lays.items()}
    res['tims300'] = dict(arm=arm_sum(T, 'dprime_tims'), tims_minus_qtof=dsum(T, 'dprime', 'dprime_tims', T.cluster.values),
                          tims_minus_P=dsum(T, 'P', 'dprime_tims', T.cluster.values))
    cov = res['arms_A']['dprime']['cov60']; emp = res['arms_A']['dprime']['empty']
    S2 = dict(cov60=cov, empty=emp, stop=bool(cov < 0.9 or emp > 0))
    a, c = res['dprime_minus_P']['all']['mean'], res['dprime_minus_P']['CHNO']['mean']
    S1 = dict(A=a, CHNO=c, line='A > −0.02 かつ CHNO > −0.03 → 止める (点推定)', stop=bool(a > -0.02 and c > -0.03))
    res.update(S1=S1, S2=S2)
    json.dump(res, open(os.path.join(EV, 'g1.json'), 'w'), indent=1, ensure_ascii=False)
    A.to_parquet(os.path.join(P111, 'g1_per_molecule.parquet'), index=False)
    print('[p111 g1]', json.dumps(dict(S1=S1, S2=S2, arms=res['arms_A'], dmp=res['dprime_minus_P'], dmd=res['dprime_minus_delta']['all'],
                                       tims=res['tims300']['tims_minus_qtof']), ensure_ascii=False), flush=True)
    if not all(v['pass_'] for v in idt.values()):
        print('[p111 g1] identity (a) 不一致 (S3 相当) → 止める'); sys.exit(3)
    if S2['stop']:
        print('[p111 g1] S2 → 配線を調べる'); sys.exit(4)
    if S1['stop']:
        print('[p111 g1] S1 STOP'); sys.exit(10)
    print('[p111 g1] S1 PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    {'g1': stage_g1}[a.stage]()
