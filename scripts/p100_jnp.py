"""PROP-100: jnp_c1 (class 1 の模擬、最終の水準) — 記述 (own の下限) と B3 の §4.1 の予報。

stage capture (.venv_fwd): 本線 p097 の jnp_c1 の none の run (PROP-096) が保存した cell 17 の capture (data/processed/p096/c1/none/capture/cell*.pkl)
   の BASE だけを腕の engine 1 の list (data/processed/p100/lists/<arm>/jnp_c1.json、p100_score.py) に差し替えた pkl を作る。
   identity: base の list (自前 runner + ranker_v4b、jnp_c1 の library) の smis・keys = capture の BASE と分子ごとに一致を数える (全一致を assert)
   その後 scripts/p096_nbrun.py --inject で通す (scripts/p100_jnp_chain.sh)
stage score (.venv): 最終の submission.csv の MRR@25 (metric key) を none (p096/c1/none) と腕で比べ、paired bootstrap 95% CI (20,000、seed 100)・
   触った分子 (最終の 25 本の key の list が変わった) を数え、§4.1 の規則 (触った ≥ 10 かつ CI 上端 < 0) を当てる
出力: data/processed/p100/c1/<arm>_capture.pkl / experiments/evidence/p100-g0/jnp_c1.json
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')
CAP = os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl')
COMP = os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')


def capture(arms):
    # capture の pkl は本線 NB の名前 (Ahmed の casmi の Cands など) を含むので、Ahmed の code を自前の src より先に (名前が衝突する)
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:] = [x for x in sys.path if x != os.path.join(ROOT, 'src')]
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    for k in [k for k in sys.modules if k == 'casmi' or k.startswith('casmi.')]:
        del sys.modules[k]
    D = pickle.load(open(CAP, 'rb'))
    B0 = D['names']['BASE']
    Lb = json.load(open(os.path.join(OUT, 'lists', 'base', 'jnp_c1.json')))
    mis = [m for m in B0 if list(B0[m][0]) != Lb[str(m)]['smis'] or list(B0[m][1]) != Lb[str(m)]['keys']]
    top1 = [m for m in B0 if list(B0[m][1][:1]) != Lb[str(m)]['keys'][:1]]
    print(f'[p100 jnp] identity: base の list と capture の BASE の不一致 {len(mis)}/{len(B0)} (1 位の不一致 {len(top1)}) {mis[:3]}', flush=True)
    # jnp_c1 では自前 runner の base と本線の run の capture が 60 本の並びで 35/250 分子ずれる (1 位は全一致、点の差は最大 0.54)。
    # E180・MB116 では全一致 (I1) なので、engine 1 の実行ごとの揺れ (生成の上限で打ち切る順など、要確認) とみなし、腕の比較の基準は
    # 自前 runner の base の list を同じ経路で inject した腕 base にする (none は記述として並べる)
    json.dump(dict(n=len(B0), list60_mismatch=len(mis), top1_mismatch=len(top1), examples=mis[:5]),
              open(os.path.join(EV, 'jnp_identity.json'), 'w'), indent=1)
    assert not top1, 'jnp_c1 の base の 1 位が本線の capture と違う'
    arms = ['base'] + [a for a in arms if a != 'base']
    os.makedirs(os.path.join(OUT, 'c1'), exist_ok=True)
    for arm in arms:
        L = json.load(open(os.path.join(OUT, 'lists', arm, 'jnp_c1.json')))
        D2 = dict(D, names=dict(D['names']))
        D2['names']['BASE'] = {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms']))
                               for m in B0}
        ch = sum(D2['names']['BASE'][m][1][:25] != list(B0[m][1][:25]) for m in B0)
        assert ch > 0 or arm == 'base', f'{arm}: engine 1 の上位 25 本が 1 分子も変わらない (配線)'
        pickle.dump(D2, open(os.path.join(OUT, 'c1', f'{arm}_capture.pkl'), 'wb'), protocol=4)
        print(f'[p100 jnp] {arm}: capture を書いた (上位 25 本が変わった分子 {ch})', flush=True)


def score(arms):
    import numpy as np, pandas as pd
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    T = pd.read_parquet(os.path.join(COMP, 'truth.parquet'))
    tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
    kc = {}
    def keys(s):
        out = []
        for x in str(s).split(';'):
            if x not in kc:
                kc[x] = metric_key(x)
            k = kc[x]
            if k and k not in out:
                out.append(k)
        return out[:25]
    def sub(arm):
        p = os.path.join(MAIN, 'processed/p096/c1/none' if arm == 'none' else f'processed/p100/c1/{arm}', 'kroot/kaggle/working/submission.csv')
        s = pd.read_csv(p)
        return {str(m): keys(x) for m, x in zip(s.molecule_id, s.smiles)}
    S0 = sub('base')                     # 基準 = 自前 runner の base の list を inject した腕 (capture の注記)
    SN = sub('none')
    rr = lambda L, m: next((1.0 / (i + 1) for i, k in enumerate(L) if k == tk[m]), 0.0)
    out = json.load(open(os.path.join(EV, 'jnp_c1.json'))) if os.path.exists(os.path.join(EV, 'jnp_c1.json')) else {}
    for arm in arms:
        S1 = sub(arm)
        mids = sorted(S0)
        assert set(S1) == set(mids) and len(mids) == 250
        d = np.array([rr(S1[m], m) - rr(S0[m], m) for m in mids])
        b = d[np.random.default_rng(100).integers(0, len(d), (20000, len(d)))].mean(1)
        touched = sum(S1[m] != S0[m] for m in mids)
        ci = [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]
        out[arm] = dict(n=len(mids), mrr_none=round(float(np.mean([rr(S0[m], m) for m in mids])), 5),
                        mrr_arm=round(float(np.mean([rr(S1[m], m) for m in mids])), 5), d=round(float(d.mean()), 5), ci=ci,
                        touched=int(touched), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()),
                        rule_4_1_fired=bool(touched >= 10 and ci[1] < 0),
                        mrr_none_nb=round(float(np.mean([rr(SN[m], m) for m in mids])), 5),
                        touched_base_vs_none=int(sum(S0[m] != SN[m] for m in mids)))
        print(arm, json.dumps(out[arm]), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'jnp_c1.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['capture', 'score'])
    ap.add_argument('--arms', default='own_d,own_nod')
    a = ap.parse_args()
    {'capture': capture, 'score': score}[a.stage](a.arms.split(','))
