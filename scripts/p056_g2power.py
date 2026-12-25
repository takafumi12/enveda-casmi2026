"""PROP-056 設計レビュー B1 (a): J-np 模擬の線 (G2) の候補 3 つの通過確率を、PROP-054 の分子ごとの差の形で計算する。

形 = PROP-054 段 2 の分子ごとの ΔMRR@5 (S3 − 基準、および C-shuf − 基準。`experiments/evidence/p054-g0/jsim_per_molecule.parquet`)。
P⊥ の入力の順とは突き合わせない (PROP-056 §3.2 の禁止事項。このスクリプトは P⊥ を作らない)。
方式は scripts/gate_power.py と同じ: 分子の差を中心化 (平均 0) → 期待効果 δ を一様に足す → 分子を復元抽出 n_sim 回 → 規則を当てる。
規則: G2-a 点推定 ≥ 0 / G2-b 点推定 ≥ −0.005 / G2-c CI 上端 ≥ 0 (正規近似 m + 1.96·sd/√n、はっきりした害だけで止める)
δ = +0.005 / 0 / −0.005 / −0.0156 (S3 並みの害)。
推奨の線 (G2-b ∧ famous の位置が動かない層の寄与 ≥ −0.005) も: 層の分子数は入力だけ (mf 表の pop と P⊥ の順) で数え、
層の分子は S3 の分子差から**無作為に**同数を選ぶ (P⊥ の層と S3 の結果は突き合わせない)。
出力: experiments/evidence/p056-prereg/g2_power.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p056_g2power.py
"""
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'experiments/evidence/p054-g0/jsim_per_molecule.parquet')
EV = os.path.join(ROOT, 'experiments/evidence/p056-prereg')
DELTAS = [0.005, 0.0, -0.005, -0.0156]
N_SIM, SEED = 20000, 54


def mrr5(pos):
    pos = np.asarray(pos, np.float64)
    return np.where((pos >= 1) & (pos <= 5), 1.0 / np.maximum(pos, 1), 0.0)


def n_fam_same():
    """J-np 模擬で famous の list の中の順位が基準と P⊥ で同じ分子数 (入力だけ。正解は読まない)。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import p056_common as C
    PC = json.load(open(os.path.join(ROOT, 'data/processed/p054/jsim/pc_lists.json')))
    mf = pd.read_parquet(os.path.join(ROOT, 'data/processed/p054/mf/jsim.parquet')).sort_values(['molecule_id', 'i'])
    mfg = {m: g for m, g in mf.groupby('molecule_id')}
    n = 0
    for m, p in PC.items():
        if not p.get('pc'):
            n += 1
            continue
        t = mfg[m]
        pop = t['pop'].to_numpy(np.float64)
        fam = int(np.argmax(pop))
        rk = [int(np.where(np.argsort(-C.s_new(a, p['pc_fz'], t['mf'].to_numpy(np.float64), pop, 0), kind='stable') == fam)[0][0])
              for a in ('base', C.MAIN)]
        n += rk[0] == rk[1]
    return n


def sim(d, delta, n_same):
    rng = np.random.default_rng(SEED)
    eff = d - d.mean() + delta
    n = len(d)
    x = eff[rng.integers(0, n, (N_SIM, n))]
    m = x.mean(1)
    hi = m + 1.96 * x.std(1, ddof=1) / np.sqrt(n)
    lay = x[:, :n_same].sum(1) / n                       # 復元抽出の先頭 n_same 本 = 無作為に選んだ層
    return {'G2-a (m >= 0)': float((m >= 0).mean()), 'G2-b (m >= -0.005)': float((m >= -0.005).mean()),
            'G2-c (CI 上端 >= 0)': float((hi >= 0).mean()),
            'G2-b ∧ 層 (推奨)': float(((m >= -0.005) & (lay >= -0.005)).mean())}


def main():
    t = pd.read_parquet(SRC)
    assert len(t) == 197, f'J-np 模擬の分子数 {len(t)} (PROP-054 は 197)'
    base = mrr5(t['pos_base'])
    ns = n_fam_same()
    print('famous の位置が動かない分子', ns, '/', len(t))
    out = {'n_fam_same': ns}
    for arm in ['S3', 'C-shuf']:
        d = mrr5(t[f'pos_{arm}']) - base
        obs = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), n_up=int((d > 0).sum()), n_down=int((d < 0).sum()), n=len(d))
        if arm == 'S3':
            assert abs(obs['mean'] + 0.0156) < 5e-4, f'S3 の J-np の Δ {obs["mean"]} が PROP-054 の −0.0156 と合わない'
        out[arm] = dict(observed=obs, power={f'{dl:+.4f}': sim(d, dl, ns) for dl in DELTAS})
        print(arm, obs)
        for dl, v in out[arm]['power'].items():
            print(f'  δ {dl}: ' + ' / '.join(f'{k} {p:.2f}' for k, p in v.items()))
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(src=SRC, n_sim=N_SIM, seed=SEED, method='gate_power と同じ (中心化 + 一様 δ + 分子の復元抽出)', shapes=out),
              open(os.path.join(EV, 'g2_power.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
