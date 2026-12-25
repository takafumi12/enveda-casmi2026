"""PROP-056 段 2 (R-jsim) の採点と線 (p056-prereg: G2 = 全体の ΔMRR@5 ≥ −0.005 ∧ famous の位置が動かない層の寄与 ≥ −0.005、点推定)。

list = PROP-054 の J-np 模擬の 25 本 (`data/processed/p054/jsim/pc_lists.json`、fold-safe の FPNet、正解だけ pool の除外から外した模擬)。ICE/GL は無し。
arm は p056_common (C-shuf⊥ の seed の分子番号は p054_jscore と同じ sorted(PC) の通し番号)。
MRR@5 = 1 / (並べ直した list の中の正解の位置) (≤ 5)、それ以外 0。正解の照合は p054_jsim.py が作った truth_keys と pc_keys (同じ chem.score_key)。
famous = list の中で pop 最大の候補 (同点は先頭)。層 = famous の list の中の順位が基準と P⊥ で同じ分子 (入力だけで決まる)。
層の寄与 = その層の分子の差の和 ÷ 全分子数。測定不能 = 正解の位置が動いた分子 (P⊥) < 5 → G2 は「未測」。
記述: C-shuf⊥・C-pop・P-coef・S3 の Δ、famous が動いた層、正解の pop の分布、E180-MH の pop の三分位の P⊥ の差を J-np の正解の pop 分布で重み直した値。
出力: experiments/evidence/p056-g0/jsim.json・jsim_per_molecule.parquet
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p056_jscore.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p056_common as C                                      # noqa: E402

ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, 'data/processed/p054/jsim')
MF = os.path.join(ROOT, 'data/processed/p054/mf')
EV = os.path.join(ROOT, 'experiments/evidence/p056-g0')
LINE, MIN_MOVED = -0.005, 5


def main():
    PC = json.load(open(os.path.join(JS, 'pc_lists.json')))
    mf = pd.read_parquet(os.path.join(MF, 'jsim.parquet')).sort_values(['molecule_id', 'i'])
    mfg = {m: g for m, g in mf.groupby('molecule_id')}
    mi_of = {m: i for i, m in enumerate(sorted(PC))}
    rows = []
    for m, p in PC.items():
        tk = set(p['truth_keys'])
        row = dict(molecule_id=m, n_pc=len(p.get('pc') or []), truth_in_pool=p['truth_in_pool'], fam_same=True)
        if not p.get('pc'):
            for a in C.ARMS:
                row[f'pos_{a}'] = 0
            rows.append(row)
            continue
        t = mfg[m]
        assert t['key'].tolist() == list(p['pc_keys']), m
        pop = t['pop'].to_numpy(np.float64)
        fam = int(np.argmax(pop))
        ti = [i for i, k in enumerate(p['pc_keys']) if k in tk]
        row['truth_pop'] = float(pop[ti[0]]) if ti else np.nan
        famrank = {}
        for a in C.ARMS:
            sc = C.s_new(a, p['pc_fz'], t['mf'].to_numpy(np.float64), pop, mi_of[m])
            o = np.argsort(-sc, kind='stable')
            famrank[a] = int(np.where(o == fam)[0][0]) + 1
            ks = [p['pc_keys'][i] for i in o]
            pos = [j + 1 for j, k in enumerate(ks) if k in tk]
            row[f'pos_{a}'] = pos[0] if pos else 0
        row['fam_rank_base'], row['fam_rank_main'] = famrank['base'], famrank[C.MAIN]
        row['fam_same'] = famrank['base'] == famrank[C.MAIN]
        rows.append(row)
    pm = pd.DataFrame(rows)
    assert len(pm) == 197, len(pm)
    r5 = lambda s: np.where((s >= 1) & (s <= 5), 1.0 / np.maximum(s, 1), 0.0)
    rng = np.random.default_rng(C.SEED)
    bi = rng.integers(0, len(pm), size=(2000, len(pm)))
    tp = pm.truth_pop.dropna()
    res = dict(n_mol=len(pm), n_truth_in_list=int((pm.pos_base > 0).sum()),
               base=dict(mrr5=float(r5(pm.pos_base).mean()), top1=int((pm.pos_base == 1).sum())),
               truth_pop_q=[float(x) for x in np.quantile(tp, [0.25, 0.5, 0.75])], n_fam_same=int(pm.fam_same.sum()))
    for a in C.ARMS[1:]:
        d = r5(pm[f'pos_{a}']) - r5(pm.pos_base)
        b = d[bi].mean(1)
        fs = pm.fam_same.to_numpy()
        res[a] = dict(d_mrr5=float(d.mean()), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                      up=int((d > 0).sum()), down=int((d < 0).sum()), top1=int((pm[f'pos_{a}'] == 1).sum()),
                      moved=int((pm[f'pos_{a}'] != pm.pos_base).sum()),
                      contrib_fam_same=float(d[fs].sum() / len(d)), contrib_fam_moved=float(d[~fs].sum() / len(d)),
                      famous_top1=int(sum(1 for m_, r in zip(pm.n_pc, pm.fam_rank_main) if m_ and r == 1)) if a == C.MAIN else None)
    res['famous_top1_base'] = int(((pm.n_pc > 0) & (pm.fam_rank_base == 1)).sum())
    s = res[C.MAIN]
    if s['moved'] < MIN_MOVED:
        g2 = '未測'
    else:
        g2 = bool(s['d_mrr5'] >= LINE and s['contrib_fam_same'] >= LINE)
    res['G2'] = dict(pass_=g2, line=LINE, d_mrr5=s['d_mrr5'], contrib_fam_same=s['contrib_fam_same'], moved=s['moved'])
    g0p = os.path.join(EV, 'g0.json')
    if os.path.exists(g0p):
        g0 = json.load(open(g0p))
        tpt = g0[C.MAIN].get('E180_MH_by_truth_pop')
        if tpt and len(tp):
            c = tpt['cuts']
            sh = dict(low=float((tp <= c[0]).mean()), mid=float(((tp > c[0]) & (tp <= c[1])).mean()), high=float((tp > c[1]).mean()))
            res['jnp_truth_pop_share_on_e180_cuts'] = sh
            res['E180_MH_Pperp_reweighted_by_jnp_pop'] = float(sum(sh[k] * tpt[k]['dMRR'] for k in sh))
            res['E180_MH_Pperp_by_tertile'] = {k: tpt[k]['dMRR'] for k in sh}
    os.makedirs(EV, exist_ok=True)
    pm.to_parquet(os.path.join(EV, 'jsim_per_molecule.parquet'), index=False)
    json.dump(res, open(os.path.join(EV, 'jsim.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
