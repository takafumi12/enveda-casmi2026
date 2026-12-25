"""PROP-054 段 2 (R-jsim) の採点と線 (p054-prereg: S3 − 基準の list の MRR@5 の点推定 ≥ 0)。

list = p054_jsim.py の 25 本 (fold-safe の FPNet、正解だけ pool の除外から外した PubChem だけの分子の模擬)。ICE/GL は無し。
arm の s_new は p054_replay.py と同じ定義 (z25、SD < 1e-9 の項は 0、list < 3 本は基準のまま、C-shuf は seed [54, 分子の通し番号])。
MRR@5 = 1 / (並べ直した list の中の正解の位置) (≤ 5 のとき、merge が使う先頭 5 本)、それ以外 0。正解の照合は runner と同じ chem.score_key
(p054_jsim.py が作った truth_keys と pc_keys、同じ関数・同じ rdkit)。CI = 分子の復元抽出 2,000 回 (seed 54)。
記述: MRR@25・1 位の数、C-pop・C-shuf、J-np の正解の pop の分布 (list に正解がある分子) で E180-MH の pop 三分位の S3 の差を重み直した値。
出力: experiments/evidence/p054-g0/jsim.json・jsim_per_molecule.parquet
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p054_jscore.py
"""
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, 'data/processed/p054/jsim')
MF = os.path.join(ROOT, 'data/processed/p054/mf')
EV = os.path.join(ROOT, 'experiments/evidence/p054-g0')
ARMS = ['base', 'S3', 'C-pop', 'C-shuf']
POP_LAM, SEED = 0.25, 54


def z25(x):
    x = np.asarray(x, np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd >= 1e-9 else np.zeros_like(x)


def s_new(arm, fz, mf, pop, mi):
    fz = np.asarray(fz, np.float64)
    if arm == 'base' or len(fz) < 3:
        return fz
    mf = np.nan_to_num(np.asarray(mf, np.float64), nan=0.0)
    if arm == 'S3':
        return z25(fz) + z25(mf)
    if arm == 'C-pop':
        return (fz - POP_LAM * pop) + 0.5 * POP_LAM * pop
    if arm == 'C-shuf':
        return z25(fz) + z25(np.random.default_rng([SEED, mi]).permutation(mf))
    raise ValueError(arm)


def main():
    PC = json.load(open(os.path.join(JS, 'pc_lists.json')))
    mf = pd.read_parquet(os.path.join(MF, 'jsim.parquet')).sort_values(['molecule_id', 'i'])
    mfg = {m: g for m, g in mf.groupby('molecule_id')}
    mi_of = {m: i for i, m in enumerate(sorted(PC))}
    rows = []
    for m, p in PC.items():
        tk = set(p['truth_keys'])
        row = dict(molecule_id=m, n_pc=len(p.get('pc') or []), truth_in_pool=p['truth_in_pool'])
        if not p.get('pc'):
            for a in ARMS:
                row[f'pos_{a}'] = 0
            rows.append(row)
            continue
        t = mfg[m]
        assert t['key'].tolist() == list(p['pc_keys']), m
        pop = t['pop'].to_numpy(np.float64)
        ti = [i for i, k in enumerate(p['pc_keys']) if k in tk]
        row['truth_pop'] = float(pop[ti[0]]) if ti else np.nan
        for a in ARMS:
            sc = s_new(a, p['pc_fz'], t['mf'].to_numpy(), pop, mi_of[m])
            o = np.argsort(-sc, kind='stable')
            ks = [p['pc_keys'][i] for i in o]
            pos = [j + 1 for j, k in enumerate(ks) if k in tk]
            row[f'pos_{a}'] = pos[0] if pos else 0
        rows.append(row)
    pm = pd.DataFrame(rows)
    r5 = lambda s: np.where((s >= 1) & (s <= 5), 1.0 / np.maximum(s, 1), 0.0)
    r25 = lambda s: np.where(s >= 1, 1.0 / np.maximum(s, 1), 0.0)
    rng = np.random.default_rng(SEED)
    bi = rng.integers(0, len(pm), size=(2000, len(pm)))
    res = dict(n_mol=len(pm), n_truth_in_list=int((pm.pos_base > 0).sum()), n_truth_in_pool=int(pm.truth_in_pool.sum()),
               base=dict(mrr5=float(r5(pm.pos_base).mean()), mrr25=float(r25(pm.pos_base).mean()), top1=int((pm.pos_base == 1).sum())))
    for a in ARMS[1:]:
        d = r5(pm[f'pos_{a}']) - r5(pm.pos_base)
        b = d[bi].mean(1)
        res[a] = dict(d_mrr5=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                      up=int((d > 0).sum()), down=int((d < 0).sum()),
                      d_mrr25=float((r25(pm[f'pos_{a}']) - r25(pm.pos_base)).mean()), top1=int((pm[f'pos_{a}'] == 1).sum()))
    res['G2_pass'] = bool(res['S3']['d_mrr5'] >= 0)
    # 記述: J-np の正解の pop 分布で E180-MH の pop 三分位の S3 の差を重み直す
    g0 = json.load(open(os.path.join(EV, 'g0.json')))
    tp = g0['S3'].get('E180_MH_by_truth_pop')
    jp = pm.truth_pop.dropna()
    if tp and len(jp):
        c = tp['cuts']
        sh = dict(low=float((jp <= c[0]).mean()), mid=float(((jp > c[0]) & (jp <= c[1])).mean()), high=float((jp > c[1]).mean()))
        res['jnp_truth_pop_share_on_e180_cuts'] = sh
        res['E180_MH_S3_reweighted_by_jnp_pop'] = float(sum(sh[k] * tp[k]['dMRR'] for k in sh))
        res['E180_MH_S3_by_tertile'] = {k: tp[k]['dMRR'] for k in sh}
        tc = g0['C-pop'].get('E180_MH_by_truth_pop')
        res['E180_MH_Cpop_reweighted_by_jnp_pop'] = float(sum(sh[k] * tc[k]['dMRR'] for k in sh))
    os.makedirs(EV, exist_ok=True)
    pm.to_parquet(os.path.join(EV, 'jsim_per_molecule.parquet'), index=False)
    json.dump(res, open(os.path.join(EV, 'jsim.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
