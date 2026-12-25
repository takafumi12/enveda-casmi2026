"""PROP-102 考察レビュー B12 (a): δ の測る版 (own3d_nodv_q) − 基準 (p097 B / jnp_c1 は PROP-100 base) の最終の差を、
分子ごとに経路 (engine 1 の段: 行・Q・表・D・dv / 融合・下流・枠) に分ける。B8 (`p102_b8_paths.py`) と同じ型で、既存の保存物だけを読む (新しい推論なし、CPU)。

engine 1 の list (data/processed/p100/lists・p102/lists、<panel>.json の smis) の鎖 (隣どうしは 1 つだけ替わる):
  base → repro (行と学習: Ahmed の特徴のまま自前の行で学ぶ) → own_d_fix (Q: FP を Q に、ENS4 を直した列) → feD_fix_jh (表: fragnet・derivation を自前の J∪H 抜き)
  → own3d_fix (D: fe_D を自前の D に) → own3d_nodv (dv: derivation の 19 列を外す) = δ の engine 1
  各段の差 c_k = e1 の RR の差 (和は e1_δ − e1_base に恒等で一致)
最終: MB116・E180 = 再生 (replay_s4) の post、jnp_c1 = NB の submission.csv (p100/c1/base・p102/c1/own3d_nodv_q)。腕は枠 Q、基準は枠 AB
経路の読み (最終の差 d が 0 でない分子ごと):
  下流   : d < 0 なのに e1 の差 ≥ 0 (engine 1 では負けていない) / d > 0 なのに e1 の差 ≤ 0 → 「下流で上がる」。融合 (c19)・XF・rank2・post・枠の Q 化を含む
           (MB116・E180 は再生の段 v4・pc_c15・c19・xf・r2・post で最初に差が出る段を記録)
  engine 1: それ以外。d を c_k のうち d と同じ符号の段に |c_k| の比で配る (主の段 = 最大の段)
集計: 層ごとに経路の和 / n (MRR の単位) と Pc = 0.10·c1 + 0.515·MB 非ペプチド + 0.385·E180 (経路の和 = δ の Pc を assert)
記述: 層ごとの e1 の段の平均 (望遠鏡の和)、e1 の差から最終の差への伝わり、list の base と再生の none の v4 の一致数
出力: experiments/evidence/p102-b12/paths.json (分子は匿名)、分子ごとの表 data/processed/p102/b12_paths.parquet (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p102_b12_paths.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

P = os.path.join(MAIN, 'processed')
CHAIN = (('base', 'p100/lists/base'), ('repro', 'p100/lists/repro'), ('own_d_fix', 'p102/lists/own_d_fix'),
         ('feD_fix_jh', 'p102/lists/feD_fix_jh'), ('own3d_fix', 'p102/lists/own3d_fix'), ('own3d_nodv', 'p102/lists/own3d_nodv'))
STEPS = ('行', 'Q', '表', 'D', 'dv')  # CHAIN の隣どうしの差の名前
PANELS = ('jnp_c1', 'mb116', 'e180_400')
VARS = ('v4', 'pc_c15', 'c19', 'xf', 'r2', 'post')
F1, F_OUT = 0.10, 0.385
EPS = 1e-9
EV = os.path.join(ROOT, 'experiments/evidence/p102-b12')


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    T = S85.truth_tables()
    tc = pd.read_parquet(os.path.join(P, 'p093/diag/jnp_c1/comp/truth.parquet'))
    T.update({str(m): (metric_key(s), s) for m, s in zip(tc.molecule_id, tc.smiles)})
    PM = pd.read_parquet(os.path.join(P, 'p096/r0_per_mol.parquet'))
    pep = PM[PM.panel == 'mb116'].drop_duplicates('molecule_id').set_index('molecule_id').pep.astype(bool).to_dict()
    # 最終の list
    fin = {}
    for panel in ('mb116', 'e180_400'):
        V = pd.read_parquet(os.path.join(P, 'p102/replay_s4/replay', panel, 'p102_variants.parquet'))
        for (x, v), g in V.groupby(['arm', 'variant']):
            if x in ('none', 'own3d_nodv_q'):
                fin[(panel, x, v)] = dict(zip(g.molecule_id.astype(str), g.smiles.astype(str)))
    for x, d in (('none', 'p100/c1/base'), ('own3d_nodv_q', 'p102/c1/own3d_nodv_q')):
        s = pd.read_csv(os.path.join(P, d, 'kroot/kaggle/working/submission.csv'))
        fin[('jnp_c1', x, 'post')] = dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))
    E1 = {(panel, a): json.load(open(os.path.join(P, d, f'{panel}.json'))) for panel in PANELS for a, d in CHAIN}
    lists = []
    for panel in PANELS:
        mids = sorted(fin[(panel, 'none', 'post')])
        assert len(mids) == {'jnp_c1': 250, 'mb116': 116, 'e180_400': 400}[panel], (panel, len(mids))
        for m in mids:
            for a, _ in CHAIN:
                assert m in E1[(panel, a)], (panel, a, m, 'engine 1 の list に分子が無い')
                lists.append((m, list(E1[(panel, a)][m]['smis'])))
            for (p_, x, v), S in fin.items():
                if p_ == panel:
                    lists.append((m, S85.toks(S[m])))
    Rk = S85.Ranker(lists, T)
    rows = []
    for panel in PANELS:
        for m in sorted(fin[(panel, 'none', 'post')]):
            r = dict(panel=panel, mid=m, pep=pep.get(m) if panel == 'mb116' else None)
            for a, _ in CHAIN:
                r[f'e1_{a}'] = S85.rr(Rk.rank(m, list(E1[(panel, a)][m]['smis']))[0])
            for (p_, x, v), S in fin.items():
                if p_ == panel:
                    r[f'{x}_{v}'] = S85.rr(Rk.rank(m, S85.toks(S[m]))[0])
            rows.append(r)
    D = pd.DataFrame(rows)
    assert D[[f'e1_{a}' for a, _ in CHAIN]].values.sum() > 0, 'engine 1 の RR が全部 0 (配線)'
    D['d'] = D['own3d_nodv_q_post'] - D['none_post']
    D['d_e1'] = D['e1_own3d_nodv'] - D['e1_base']
    for i, st in enumerate(STEPS):
        D[f'c_{st}'] = D[f'e1_{CHAIN[i + 1][0]}'] - D[f'e1_{CHAIN[i][0]}']
    assert np.allclose(D[[f'c_{s}' for s in STEPS]].sum(axis=1), D['d_e1']), '段の差の和が e1 の差と違う'
    # 経路への配分
    paths = ('下流',) + STEPS
    for p_ in paths:
        D[f'a_{p_}'] = 0.0
    prim, first = [], []
    for i, r in D.iterrows():
        d = r['d']
        if abs(d) <= EPS:
            prim.append(''); first.append(''); continue
        sg = np.sign(d)
        if sg * r['d_e1'] <= EPS:
            D.at[i, 'a_下流'] = d; prim.append('下流')
            if r['panel'] != 'jnp_c1':
                first.append(next((v for v in VARS if sg * (r[f'own3d_nodv_q_{v}'] - r[f'none_{v}']) > EPS), '?'))
            else:
                first.append('')
            continue
        w = {s: max(sg * r[f'c_{s}'], 0.0) for s in STEPS}
        tot = sum(w.values())
        assert tot > 0
        for s in STEPS:
            D.at[i, f'a_{s}'] = d * w[s] / tot
        prim.append(max(w, key=w.get)); first.append('')
    D['path'] = prim; D['first_stage'] = first
    assert np.allclose(D[[f'a_{p_}' for p_ in paths]].sum(axis=1), D['d'])
    layers = {'jnp_c1': D.panel == 'jnp_c1', 'MB116_nonpep': (D.panel == 'mb116') & (D.pep == False),  # noqa: E712
              'E180_400': D.panel == 'e180_400', 'MB116': D.panel == 'mb116'}
    out = dict(chain=[a for a, _ in CHAIN], steps=list(STEPS), layers={})
    for ln, mk in layers.items():
        g = D[mk]
        n = len(g)
        mv = g[g.d.abs() > EPS]
        o = dict(n=n, d=round(float(g.d.mean()), 5), d_e1=round(float(g.d_e1.mean()), 5),
                 e1_steps={s: round(float(g[f'c_{s}'].mean()), 5) for s in STEPS},
                 path_mrr={p_: round(float(g[f'a_{p_}'].sum() / n), 5) for p_ in paths},
                 path_down={p_: round(float(g[f'a_{p_}'].clip(upper=0).sum() / n), 5) for p_ in paths},
                 path_up={p_: round(float(g[f'a_{p_}'].clip(lower=0).sum() / n), 5) for p_ in paths},
                 n_moved=int(len(mv)), n_down=int((mv.d < 0).sum()), n_up=int((mv.d > 0).sum()),
                 n_by_primary={k: int(v) for k, v in mv.path.value_counts().items()},
                 n_by_primary_down={k: int(v) for k, v in mv[mv.d < 0].path.value_counts().items()},
                 first_stage_down={k: int(v) for k, v in mv[(mv.path == '下流') & (mv.d < 0)].first_stage.value_counts().items() if k})
        # 伝わり: e1 が動いた分子のうち最終も動いた割合、e1 の差の和に対する最終の差の和 (記述)
        e1m = g[g.d_e1.abs() > EPS]
        o['transfer'] = dict(n_e1_moved=int(len(e1m)), n_e1_moved_final_moved=int((e1m.d.abs() > EPS).sum()),
                             sum_d_over_sum_de1_on_e1_moved=(round(float(e1m.d.sum() / e1m.d_e1.sum()), 3) if abs(e1m.d_e1.sum()) > EPS else None))
        if ln == 'MB116_nonpep':
            ids = {m: k + 1 for k, m in enumerate(mv.sort_values(['d', 'mid']).mid)}
            o['molecules'] = [dict(m=f'm{ids[r["mid"]]}', d=round(r['d'], 4), d_e1=round(r['d_e1'], 4), path=r['path'], first_stage=r['first_stage'],
                                   e1={a: round(r[f'e1_{a}'], 3) for a, _ in CHAIN},
                                   stages_base={v: round(r[f'none_{v}'], 3) for v in VARS},
                                   stages_arm={v: round(r[f'own3d_nodv_q_{v}'], 3) for v in VARS})
                              for _, r in mv.sort_values(['d', 'mid']).iterrows()]
        out['layers'][ln] = o
    L = out['layers']
    w = {'jnp_c1': F1, 'MB116_nonpep': 1 - F1 - F_OUT, 'E180_400': F_OUT}
    out['Pc_by_path'] = {p_: round(sum(w[ln] * L[ln]['path_mrr'][p_] for ln in w), 5) for p_ in paths}
    out['Pc_by_path_f1_0.30'] = {p_: round(sum(x * L[ln]['path_mrr'][p_] for ln, x in
                                               {'jnp_c1': 0.30, 'MB116_nonpep': 1 - 0.30 - F_OUT, 'E180_400': F_OUT}.items()), 5) for p_ in paths}
    out['Pc'] = round(sum(w[ln] * L[ln]['d'] for ln in w), 5)
    s4 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4/score.json')))
    ref = s4['cmp']['own3d_nodv_q']['Pc']
    out['identity_Pc_vs_p102_s4'] = [out['Pc'], ref]
    assert abs(out['Pc'] - ref) < 1e-4, f'δ の Pc が p102-s4 と違う {out["Pc"]} vs {ref}'
    assert abs(sum(out['Pc_by_path'].values()) - out['Pc']) < 1e-4
    # 記述: engine 1 の list の base と再生の none の v4 の RR の一致 (B8 の注記と同じ型)
    out['e1_list_vs_replay_v4_none_mismatch'] = {pn: int((D[D.panel == pn].e1_base - D[D.panel == pn].none_v4).abs().gt(EPS).sum())
                                                 for pn in ('mb116', 'e180_400')}
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'paths.json'), 'w'), ensure_ascii=False, indent=1)
    D.to_parquet(os.path.join(P, 'p102/b12_paths.parquet'), index=False)
    print(json.dumps({k: v for k, v in out.items() if k != 'layers'}, ensure_ascii=False))
    for ln, o in L.items():
        print(ln, json.dumps({k: v for k, v in o.items() if k != 'molecules'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
