"""PROP-105 起案時の計算 (.venv、rdkit 2026.3.3、採点は casmi.metric の key = p085_score.Ranker):
PROP-104 段 0 の δ′4 の再生 (data/processed/p104/replay/e180_400・mb116_pepfree の variants.parquet、post) から
腕 alpha<v> − base の分子ごとの RR の差を出し、E180 rest1172 (n 1172) で主の読み「paired 95% CI の下端 > 0」が通る確率を
観測の差の形を保った bootstrap で計算する (δ を一様に足す、gate_power.power と同じ中心化。n は 1172 を復元抽出)。
出力: experiments/evidence/p105-draft-power/power.json (分子ごとの表は出さない)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p105_draft_power.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p104/replay')
OUT = os.path.join(ROOT, 'experiments/evidence/p105-draft-power')


def per_mol(d):
    X = pd.read_parquet(os.path.join(RP, d, 'variants.parquet'))
    X = X[X.variant == 'post'].copy(); X['molecule_id'] = X.molecule_id.astype(str)
    T = S85.truth_tables()
    lists = [(m, S85.toks(s)) for m, s in zip(X.molecule_id, X.smiles)]
    assert lists, d
    R = S85.Ranker(lists, T)
    rr = {}
    for a, m, s in zip(X.arm, X.molecule_id, X.smiles):
        rr[(a, m)] = S85.rr(R.rank(m, S85.toks(s))[0])
    arms = list(dict.fromkeys(X.arm)); mids = sorted(set(X[X.arm == 'base'].molecule_id))
    return {a: np.array([rr[(a, m)] - rr[('base', m)] for m in mids]) for a in arms if a.startswith('alpha')}, len(mids)


def power(d, delta, n, n_sim=4000, seed=0):
    base = d - d.mean(); eff = base + delta
    rng = np.random.default_rng(seed); ok = 0
    for _ in range(n_sim):
        x = eff[rng.integers(0, len(eff), n)]
        ok += (x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(n)) > 0
    p = ok / n_sim
    return round(p, 4), round(float(np.sqrt(p * (1 - p) / n_sim)), 4)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {'source': 'PROP-104 段 0 の再生 (p104-s0-t2 と同じ variants.parquet、post、GL2 の欠測は None のまま)', 'panels': {}}
    for d in ('e180_400', 'mb116_pepfree'):
        D, n = per_mol(d)
        res['panels'][d] = {a: dict(n=n, mean=round(float(v.mean()), 5), sd=round(float(v.std(ddof=1)), 4), n_up=int((v > 0).sum()), n_down=int((v < 0).sum()))
                            for a, v in D.items()}
        print(d, res['panels'][d], flush=True)
        if d == 'e180_400':
            v = D['alpha0.4']
            res['power_rest1172'] = {'shape': 'e180_400 の alpha0.4 − base の差を中心化', 'rule': 'paired 95% CI (正規近似) の下端 > 0', 'n': 1172,
                                     'by_delta': {str(dl): power(v, dl, 1172) for dl in (0.0, 0.003, 0.005, 0.0075, 0.010, 0.0155)}}
            res['se_rest1172'] = round(float(v.std(ddof=1) / np.sqrt(1172)), 4)
            print(res['power_rest1172'], res['se_rest1172'], flush=True)
            E = v
        else:
            M = D['alpha0.4']
    # 同時通過 (設計レビュー R12): (a) rest1172 の CI 下端 > 0、(b) MB 32 の CI 上端 ≥ 0、(c) 0.515·MB + 0.385·E180 ≥ 0 (c1 は未測で 0)
    # MB は add 前の in-sample の差 (参考。LOO・add 後で変わる)、E180 は 400 の形を 1172 で。δ_MB は 0 と観測値の 2 通り
    rng = np.random.default_rng(1); out = {}
    for dE in (0.005, 0.0075, 0.010):
        for dM in (0.0, round(float(M.mean()), 4)):
            e0 = E - E.mean() + dE; m0 = M - M.mean() + dM; ok = np.zeros(3, int); both = 0
            for _ in range(4000):
                x = e0[rng.integers(0, len(e0), 1172)]; y = m0[rng.integers(0, len(m0), len(m0))]
                a = x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(len(x)) > 0
                b = y.mean() + 1.96 * y.std(ddof=1) / np.sqrt(len(y)) >= 0
                c = 0.515 * y.mean() + 0.385 * x.mean() >= 0
                ok += [a, b, c]; both += a and b and c
            out[f'dE{dE}_dM{dM}'] = dict(a=round(ok[0] / 4000, 3), b=round(ok[1] / 4000, 3), c=round(ok[2] / 4000, 3), joint=round(both / 4000, 3))
    res['joint_pass'] = {'note': 'MB は add 前の in-sample の差の形 (参考)、c1 は未測で 0', 'by_delta': out}
    print(out, flush=True)
    json.dump(res, open(os.path.join(OUT, 'power.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
