"""PROP-033 S4: 部品の変種 (p033_parts.py の p033_variants.parquet) を外部 panel の正解で採点し、部品ごとの表を作る。

各変種の list は提出と同じ後処理 (stereo 除去 + metric key で重複除去、25 本) をしてから、metric key で正解の順位を取る
(metric は 10-07 から予測側の stereo も除く — discussion 746878)。25 位の外は 26 位として上がった/下がったを数える。
比べ方 (PROP-033 §2.4): LOO = v180 − (v180 から外した版)、add-one = (A に足した版) − A。どちらも「部品を入れた側 − 入れない側」。
ΔMRR@25 の CI は casmi.metric.paired_delta_ci (2,000 回)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p033_score.py --panel mb116 --variants <p033_variants.parquet> --out experiments/evidence/p033-parts/
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok

PARTS = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7a', 'p7b', 'p7', 'p4p6']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--variants', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'truth.parquet'))
    tk = dict(zip(truth.molecule_id, truth.key))
    df = pd.read_parquet(a.variants)
    df = df[df.molecule_id.isin(tk)]
    kc = {}
    def keys_of(s):
        out = []
        for g in dedupe_candidates([x for x in s.split(';') if x and x != 'CCO'], 25):
            if g not in kc:
                kc[g] = metric_key(g)
            out.append(kc[g])
        return out
    R, L = {}, {}
    for v, g in df.groupby('variant'):
        r, l = {}, {}
        for m, s in zip(g.molecule_id, g.smiles):
            ks = keys_of(s)
            l[m] = ks
            r[m] = (ks.index(tk[m]) + 1) if tk[m] in ks else 26
        R[v], L[v] = r, l
    mids = sorted(tk)
    for v in R:
        assert set(R[v]) == set(mids), (v, len(R[v]), len(mids))
    rr = {v: np.array([1.0 / R[v][m] if R[v][m] <= 25 else 0.0 for m in mids]) for v in R}
    summ = {v: dict(mrr25=float(rr[v].mean()), hit1=float(np.mean([R[v][m] == 1 for m in mids])),
                    hit25=float(np.mean([R[v][m] <= 25 for m in mids]))) for v in R}
    rows = []
    for p in PARTS:
        for kind, with_, without in (('LOO', 'v180', f'v180-{p}'), ('add', f'A+{p}', 'A')):
            if with_ not in R or without not in R:
                continue
            touched = sum(L[with_][m] != L[without][m] for m in mids)
            up = sum(R[with_][m] < R[without][m] for m in mids)
            down = sum(R[with_][m] > R[without][m] for m in mids)
            d, (lo, hi) = paired_delta_ci(rr[without], rr[with_])
            ps = float(binomtest(up, up + down).pvalue) if up + down else 1.0
            sig = (lo > 0 or hi < 0) and up + down >= 8 and ps < 0.05      # 事前登録 (p033-parts-prereg・追加レビュー B2)
            rows.append(dict(panel=a.panel, part=p, kind=kind, n_mol=len(mids), touched=touched, truth_up=up, truth_down=down,
                             d_mrr=d, ci_lo=lo, ci_hi=hi, sign_p=ps,
                             reading=('効く' if lo > 0 else '害') if sig else '読めない'))
    tab = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    tab.to_csv(os.path.join(a.out, f'parts_{a.panel}.csv'), index=False)
    pd.DataFrame([dict(molecule_id=m, **{v: R[v][m] for v in R}) for m in mids]).to_parquet(os.path.join(a.out, f'ranks_{a.panel}.parquet'), index=False)
    json.dump(dict(panel=a.panel, n_mol=len(mids), summary=summ), open(os.path.join(a.out, f'summary_{a.panel}.json'), 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(json.dumps({k: summ[k] for k in ('v180', 'A', 'b421_real') if k in summ}))
    print(tab.to_string(index=False, float_format=lambda x: f'{x:+.4f}'))


if __name__ == '__main__':
    main()
