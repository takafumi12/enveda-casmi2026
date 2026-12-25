"""PROP-096 段 2 (a): p097 の上の全段の再生 (scripts/p096_replay.py) の採点 (.venv、公式 rdkit 2026.3.3、casmi.metric の key)。

入力: data/processed/p096/replay/replay/<panel>/{p096_variants.parquet, p096_meta.json}、層は段 0 の分子ごとの表
(data/processed/p096/r0_per_mol.parquet の has_mh・sib・pep、scripts/p096_rmeter_score.py)。
腕 Q − none の最終の 25 本 (variant post) で、層ごとに MRR@25・recall@25 の paired 差 (bootstrap 20,000、seed 96)・触った (最終の 25 本の key の
list が変わった分子)・上がる/下がる。
止める条件 (a) (`submission-p096-rule`): 害の層 = E180 MH・E180 兄弟なし・MB116 非ペプチド のどれかで、触った ≥ 10 かつ
MRR (または recall@25) の差の 95% CI 上端 < 0 → 発火。枠 (PubChem の 25 本) の水準の同じ検査は段 0 (`p096-g0`) で不発。
出力: experiments/evidence/p096-s2/s2.json、分子ごとの表は data/processed/p096/s2_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p096_s2_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p096/replay/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p096-s2')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
HARM = ('E180_MH', 'E180_sibless', 'MB116_nonpep')


def boot(d, n=20000, seed=96):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id')
    PM = PM.set_index(PM.molecule_id.astype(str).rename('mid'))
    rows, metas = [], {}
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(RP, panel, 'p096_variants.parquet'))
        meta = json.load(open(os.path.join(RP, panel, 'p096_meta.json')))
        metas[panel] = dict(n_mol=meta['n_mol'], n_added=meta['n_added'], moved_post=meta['moved_post'],
                            diff_vs_p097_B={a: meta['arms'][a]['diff_vs_p097_B'] for a in meta['arms']},
                            gl2_missing={a: meta['arms'][a].get('gl2_missing_cand') for a in meta['arms']},
                            merge={a: (meta['arms'][a].get('merge') or {}) for a in meta['arms']})
        S = {}
        for (a, v), g in V.groupby(['arm', 'variant']):
            S[(a, v)] = dict(zip(g.molecule_id.astype(str), g.smiles.astype(str)))
        mids = sorted(S[('none', 'post')])
        lists = [(m, S85.toks(S[(a, 'post')][m])) for a in ('none', 'Q') for m in mids]
        Rk = S85.Ranker(lists, T)
        for m in mids:
            r0, k0 = Rk.rank(m, S85.toks(S[('none', 'post')][m]))
            r1, k1 = Rk.rank(m, S85.toks(S[('Q', 'post')][m]))
            rows.append(dict(panel=panel, molecule_id=m, rr_none=S85.rr(r0), rr_Q=S85.rr(r1), touched=k0 != k1,
                             top1_changed=S85.toks(S[('none', 'post')][m])[:1] != S85.toks(S[('Q', 'post')][m])[:1]))
    R = pd.DataFrame(rows)
    assert R.molecule_id.isin(PM.index).all(), '段 0 の層の表に無い分子'
    for c in ('has_mh', 'sib', 'pep'):
        R[c] = R.molecule_id.map(PM[c])
    R['rec_none'], R['rec_Q'] = (R.rr_none > 0).astype(float), (R.rr_Q > 0).astype(float)
    R.to_parquet(os.path.join(MAIN, 'processed/p096/s2_per_molecule.parquet'))
    e = R.panel.str.startswith('e180')
    layers = {'E180_all': e, 'E180_MH': e & R.has_mh, 'E180_noMH': e & ~R.has_mh, 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & ~R.pep}
    out = dict(panels=metas, layers={}, stop_a=dict(fired=False, by=[]))
    for L, mk in layers.items():
        g = R[mk]
        d, dr = (g.rr_Q - g.rr_none).values, (g.rec_Q - g.rec_none).values
        o = dict(n_mol=int(len(g)), mrr25_none=round(float(g.rr_none.mean()), 5), mrr25_Q=round(float(g.rr_Q.mean()), 5),
                 recall_none=round(float(g.rec_none.mean()), 4), recall_Q=round(float(g.rec_Q.mean()), 4),
                 mrr_given_c_none=round(float(g.rr_none[g.rec_none > 0].mean()), 4) if (g.rec_none > 0).any() else None,
                 mrr_given_c_Q=round(float(g.rr_Q[g.rec_Q > 0].mean()), 4) if (g.rec_Q > 0).any() else None,
                 d_mrr=round(float(d.mean()), 5), ci_mrr=boot(d), d_recall=round(float(dr.mean()), 5), ci_recall=boot(dr),
                 up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()), touched=int(g.touched.sum()), top1_changed=int(g.top1_changed.sum()),
                 sum_rr=round(float(d.sum()), 3))
        out['layers'][L] = o
        if L in HARM and o['touched'] >= 10 and (o['ci_mrr'][1] < 0 or o['ci_recall'][1] < 0):
            out['stop_a']['fired'] = True
            out['stop_a']['by'].append(L)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 's2.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
