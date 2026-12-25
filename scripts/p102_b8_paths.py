"""PROP-102 設計レビュー 2 巡目 B8 (1) — §1.2 検査 (0): MB116 非ペプチド 32 分子で最終が動いた分子の経路を、
PROP-100 の既存の出力 (p100-g0) から分ける (新しい計算なし、CPU 数分)。

腕 (PROP-100): base (ranker_v4b) / repro (Ahmed の特徴・自前の行と学習) / own_d (Q + Ahmed の fe_D・自前の行) / own_nod (D なし)。
表 (fragnet・derivation) は全腕で Ahmed のまま → 表の経路は分けられない (記述)。
経路の読み (own_d − base の最終 RR の差が 0 でない分子ごと):
  段 = 全段の再生の各 variant (v4・c19・xf・r2・post) の RR。経路は再生の v4 (engine 1 の出力) で分ける
  (e1 = PROP-100 L1 の engine 1 単独の RR も記録するが、L1 の list と再生の v4 は base でも RR が違う分子がある → 要確認、記述だけ)。
  行の経路   : repro の v4 が base より下 (行と学習だけで落ちる)
  FP の経路  : repro の v4 は base 以上、腕の v4 が repro より下 (Q に替えて落ちる)
  D の経路   : own_d と own_nod の v4 が違う (D の有無で動く。向きを記録)
  下流の経路 : 腕の v4 が base 以上なのに最終が下 (engine 1 の後の段で落ちる、最初に下がる段を記録)
出力: experiments/evidence/p102-b8/paths.json (分子は匿名の番号、ID・SMILES は出さない)、
      分子ごとの表 data/processed/p102/b8_paths.parquet (git 外)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_b8_paths.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

P100 = os.path.join(MAIN, 'processed/p100')
ARMS = ('own_d', 'own_nod', 'repro')
VARS = ('v4', 'c19', 'xf', 'r2', 'post')  # 本線の順 (arch_funnel・p070_gate0): engine 1 → 融合 (f80) と group (c19) → XF → rank2 → post
EPS = 1e-9


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel == 'mb116'].drop_duplicates('molecule_id').set_index('molecule_id')
    nonpep = sorted(PM.index[~PM.pep.astype(bool)].astype(str))
    assert len(nonpep) == 32, len(nonpep)
    E1 = pd.read_parquet(os.path.join(P100, 'e1_per_molecule.parquet'))
    E1 = E1[E1.panel == 'mb116'].pivot(index='mid', columns='arm', values='rr')
    assert {'base', *ARMS} <= set(E1.columns), E1.columns
    st = {}
    for arm in ARMS:
        V = pd.read_parquet(os.path.join(P100, 'replay', arm, 'replay', 'mb116', 'p100_variants.parquet'))
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        assert set(nonpep) <= set(S[('none', 'post')]), arm
        Rk = S85.Ranker([(m, S85.toks(S[(x, v)][m])) for x in ('none', arm) for v in VARS for m in nonpep], T)
        for x in ('none', arm):
            key = 'base' if x == 'none' else arm
            for v in VARS:
                for m in nonpep:
                    r, _ = Rk.rank(m, S85.toks(S[(x, v)][m]))
                    rr = S85.rr(r)
                    if key == 'base' and (key, v, m) in st:
                        assert abs(st[(key, v, m)] - rr) < EPS, ('base の再生が腕で違う', v, m)
                    st[(key, v, m)] = rr
    rows = []
    for m in nonpep:
        r = dict(mid=m, e1_base=E1.loc[m, 'base'], **{f'e1_{a}': E1.loc[m, a] for a in ARMS})
        for k in ('base', *ARMS):
            for v in VARS:
                r[f'{k}_{v}'] = st[(k, v, m)]
        rows.append(r)
    D = pd.DataFrame(rows)
    os.makedirs(os.path.join(MAIN, 'processed/p102'), exist_ok=True)
    D.to_parquet(os.path.join(MAIN, 'processed/p102/b8_paths.parquet'), index=False)
    ids = {m: i + 1 for i, m in enumerate(D.assign(o=D.own_d_post - D.base_post).sort_values(['o', 'mid']).mid)}  # 腕をまたいで同じ匿名番号
    out = dict(n=len(D), arms={})
    for arm in ARMS:
        d = D[f'{arm}_post'] - D['base_post']
        mv = D[d.abs() > EPS].copy(); mv['d'] = d[d.abs() > EPS]
        mv = mv.sort_values('d')
        recs = []
        for _, r in mv.iterrows():
            v4 = {k: r[f'{k}_v4'] for k in ('base', *ARMS)}
            dv4 = v4[arm] - v4['base']
            path = []
            if v4['repro'] < v4['base'] - EPS:
                path.append('行')
            if arm != 'repro' and v4['repro'] >= v4['base'] - EPS and v4[arm] < v4['repro'] - EPS:
                path.append('FP')
            if arm in ('own_d', 'own_nod') and abs(v4['own_d'] - v4['own_nod']) > EPS:
                path.append('D(' + ('D が良い' if v4['own_d'] > v4['own_nod'] else 'D が悪い') + ')')
            if r['d'] < 0 and dv4 >= -EPS:
                first = next((v for v in VARS if r[f'{arm}_{v}'] < r[f'base_{v}'] - EPS), None)
                path.append(f'下流 (最初に下がる段 {first})')
            if r['d'] > 0 and dv4 <= EPS:
                path.append('下流で上がる')
            recs.append(dict(m=f'm{ids[r["mid"]]}', d_final=round(r['d'], 4), d_v4=round(dv4, 4),
                             v4={k: round(x, 3) for k, x in v4.items()},
                             e1={k: round(r[f'e1_{k}'], 3) for k in ('base', *ARMS)},
                             stages_base={v: round(r[f'base_{v}'], 3) for v in VARS},
                             stages_arm={v: round(r[f'{arm}_{v}'], 3) for v in VARS}, path=path))
        out['arms'][arm] = dict(d_mean=round(float(d.mean()), 4), n_up=int((d > EPS).sum()), n_down=int((d < -EPS).sum()),
                                sum_down=round(float(d[d < 0].sum()), 4), sum_up=round(float(d[d > 0].sum()), 4), molecules=recs)
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p102-b8'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p102-b8/paths.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
