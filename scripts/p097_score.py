"""PROP-097 段 0 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p097-prereg/rules.json。

入力: data/processed/p097/replay/<panel>/{p097_variants.parquet, p097_meta.json} (scripts/p097_replay.py)
出力: experiments/evidence/p097-g0/g0.json (層ごとの要約)、分子ごとの表は data/processed/p097/g0/per_molecule.parquet (commit しない)
  腕 A・D・B − none の ΔMRR (post、paired bootstrap 2,000、seed 0)・上がる/下がる・触った (最終 25 本の公式 key の list が変わった)、
  層 = E180 の N1 全体・兄弟なし・NH4 を持つ・WL を持つ / MB116 全体。§3.5 の拒否は記述 (既定 B)。
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p097_score.py
"""
import hashlib, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p097/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p097-g0')
RULES = os.path.join(ROOT, 'experiments/evidence/p097-prereg/rules.json')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
ARMS = ('B', 'A', 'D')


def boot(d, n=2000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 2:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    assert hashlib.sha256(open(RULES, 'rb').read()).hexdigest().startswith('eec1a582')
    T = S85.truth_tables()
    P76 = S85.per76()
    PR = pd.read_parquet(os.path.join(MAIN, 'processed/p097/prep/n1_per_molecule.parquet')).set_index('molecule_id')
    rows, metas = [], {}
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(RP, panel, 'p097_variants.parquet'))
        V = V[V.variant == 'post']
        S = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        meta = json.load(open(os.path.join(RP, panel, 'p097_meta.json')))
        metas[panel] = dict(check=meta['check'], p097_health={a: meta['arms'][a].get('p097_health') for a in ARMS})
        n1 = set(meta['n1'])
        mids = sorted(S['none'])
        lists = [(m, S85.toks(S[a][m])) for a in S for m in mids]
        Rk = S85.Ranker(lists, T)
        for m in mids:
            r0, k0 = Rk.rank(m, S85.toks(S['none'][m]))
            rec = dict(panel=panel, molecule_id=m, n1=m in n1, rr_none=S85.rr(r0))
            for a in ARMS:
                r, k = Rk.rank(m, S85.toks(S[a][m]))
                rec[f'rr_{a}'] = S85.rr(r)
                rec[f'touched_{a}'] = k != k0
            rows.append(rec)
    R = pd.DataFrame(rows)
    R['sib'] = R.molecule_id.map(lambda m: P76.at[m, 'sib'] if m in P76.index else None)
    R['nh4'] = R.molecule_id.map(lambda m: bool(PR.at[m, 'nh4']) if m in PR.index else False)
    R['wl'] = R.molecule_id.map(lambda m: bool(PR.at[m, 'wl']) if m in PR.index else False)
    os.makedirs(os.path.join(MAIN, 'processed/p097/g0'), exist_ok=True)
    R.to_parquet(os.path.join(MAIN, 'processed/p097/g0/per_molecule.parquet'))
    e = R.panel.str.startswith('e180')
    layers = {'E180_all': e, 'E180_N1': e & R.n1, 'E180_N1_sibless': e & R.n1 & (R.sib == False),  # noqa: E712
              'E180_N1_nh4': e & R.n1 & R.nh4, 'E180_N1_wl': e & R.n1 & R.wl, 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': R.panel == 'mb116'}
    out = dict(rules_sha256_prefix='eec1a582', panels=metas, layers={})
    for L, mk in layers.items():
        g = R[mk]
        o = dict(n=int(len(g)), mrr_none=round(float(g.rr_none.mean()), 5))
        for a in ARMS:
            d = (g[f'rr_{a}'] - g.rr_none).values
            o[a] = dict(mrr=round(float(g[f'rr_{a}'].mean()), 5), d=round(float(d.mean()), 5), ci95=boot(d), up=int((d > 1e-12).sum()),
                        down=int((d < -1e-12).sum()), touched=int(g[f'touched_{a}'].sum()), sum_rr=round(float(d.sum()), 3))
        out['layers'][L] = o
    lay = out['layers']['E180_sibless']['A']
    out['rejection_3_5_A'] = dict(layer='E180_sibless (§3.5 の拒否の層、A − none)', touched=lay['touched'], ci95=lay['ci95'],
                                  would_reject_A=bool(lay['touched'] >= 10 and lay['ci95'][1] < 0), note='既定 B のため記述だけ')
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
