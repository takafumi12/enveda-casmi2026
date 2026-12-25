"""PROP-102 考察レビュー 2 巡目 R23・R24: `p102_b12_paths.py` の分子ごとの表を読み直す (新しい推論なし、CPU 数秒)。

R23: 「下流」に置いた分子を、段 0 の分子ごとの表 (`p102/s0_per_molecule.parquet`) で 2 つに分ける
  枠 Q  : engine 1 = base のまま枠の FPNet だけ Q にした腕 (rr_q) が、最終の差 d と同じ向きに動く (枠 Q だけで再現)
  受け  : rr_q は動かず (または逆向き)、engine 1 を自前の D にした腕 (rr_own_d、枠 AB) が d と同じ向きに動く
          (engine 1 の正解の順位は同じでも、engine 1 の点・下位の並びが変わり base に合わせた下流がそれを受ける型)
  他    : どちらでも再現しない
  s0 の腕は段 0 の縮めた腕 (own_d、ENS4 の欠けの前) で δ そのものではない → 札は「再現の有無」の記述
R24: 配分の規則を替えた感度。b12 は「e1 の差が d と同じ向きなら d 全部を engine 1 の段へ」(engine 1 優先)。
  別の規則「|e1 の差| までは engine 1、超えた分 (d − d_e1) は下流」(下流優先の上限側) で Pc の経路を出し直す
  (d と d_e1 が同符号で |d| < |d_e1| のときは d 全部を engine 1、逆符号・d_e1 = 0 は b12 と同じく下流)
出力: experiments/evidence/p102-b12/split.json (分子は匿名)
usage: CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_b12b_split.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p102-b12')
STEPS = ('行', 'Q', '表', 'D', 'dv')
F1, F_OUT = 0.10, 0.385
EPS = 1e-9


def main():
    D = pd.read_parquet(os.path.join(P, 'p102/b12_paths.parquet'))
    S0 = pd.read_parquet(os.path.join(P, 'p102/s0_per_molecule.parquet'))
    S0 = S0.assign(mid=S0.molecule_id.astype(str)).set_index(['panel', 'mid'])
    assert len(D) == 766, len(D)
    miss = [(p, m) for p, m in zip(D.panel, D.mid) if (p, m) not in S0.index]
    assert not miss, f's0 の表に無い分子 {miss[:5]}'
    for c in ('rr_none', 'rr_q', 'rr_own_d'):
        D[c] = [float(S0.loc[(p, m), c]) for p, m in zip(D.panel, D.mid)]
    nc1 = D.panel != 'jnp_c1'  # s0 の jnp_c1 は NB の腕 (rr_base 等) で rr_q が無い。c1 の下流は 0 分子 (b12)
    assert not D.loc[nc1, ['rr_none', 'rr_q', 'rr_own_d']].isna().any().any()
    assert D.loc[nc1, ['rr_none', 'rr_q', 'rr_own_d']].values.sum() > 0
    assert not ((D.panel == 'jnp_c1') & (D.path == '下流')).any(), 'c1 に下流の分子がある (s0 で分けられない)'
    # R23: 下流の分子を 枠 Q / 受け / 他 に
    lab = []
    for _, r in D.iterrows():
        if r['path'] != '下流':
            lab.append(''); continue
        sg = np.sign(r['d'])
        if sg * (r['rr_q'] - r['rr_none']) > EPS:
            lab.append('枠Q')
        elif sg * (r['rr_own_d'] - r['rr_none']) > EPS:
            lab.append('受け')
        else:
            lab.append('他')
    D['down_kind'] = lab
    for k in ('枠Q', '受け', '他'):
        D[f'a_下流_{k}'] = np.where(D.down_kind == k, D['a_下流'], 0.0)
    assert np.allclose(D[[f'a_下流_{k}' for k in ('枠Q', '受け', '他')]].sum(axis=1), D['a_下流'])
    # R24: 下流優先の規則
    alt = {f'b_{s}': np.zeros(len(D)) for s in ('下流',) + STEPS}
    for i, r in enumerate(D.itertuples(index=False)):
        d, de = r.d, r.d_e1
        if abs(d) <= EPS:
            continue
        if np.sign(d) * de <= EPS:
            alt['b_下流'][i] = d; continue
        e1_part = d if abs(d) <= abs(de) else de  # engine 1 は |d_e1| まで
        alt['b_下流'][i] = d - e1_part
        c = np.array([getattr(r, f'c_{s}') for s in STEPS])
        w = np.maximum(np.sign(d) * c, 0.0)
        assert w.sum() > 0
        for s, ws in zip(STEPS, w):
            alt[f'b_{s}'][i] = e1_part * ws / w.sum()
    for k, v in alt.items():
        D[k] = v
    assert np.allclose(D[list(alt)].sum(axis=1), D['d'])
    layers = {'jnp_c1': D.panel == 'jnp_c1', 'MB116_nonpep': (D.panel == 'mb116') & (D.pep == False),  # noqa: E712
              'E180_400': D.panel == 'e180_400'}
    wts = {0.10: {'jnp_c1': F1, 'MB116_nonpep': 1 - F1 - F_OUT, 'E180_400': F_OUT},
           0.30: {'jnp_c1': 0.30, 'MB116_nonpep': 1 - 0.30 - F_OUT, 'E180_400': F_OUT}}
    cols_r23 = ['a_下流_枠Q', 'a_下流_受け', 'a_下流_他'] + [f'a_{s}' for s in STEPS]
    cols_r24 = list(alt)
    out = dict(note='b12 の表の読み直し (R23・R24)。s0 の腕は段 0 の縮めた腕で、δ そのものではない', layers={})
    for ln, mk in layers.items():
        g = D[mk]; n = len(g)
        o = dict(n=n, d=round(float(g.d.mean()), 5),
                 r23_path_mrr={c[2:]: round(float(g[c].sum() / n), 5) for c in cols_r23},
                 r24_path_mrr={c[2:]: round(float(g[c].sum() / n), 5) for c in cols_r24},
                 n_down_by_kind={k: int(((g.down_kind == k) & (g.d < -EPS)).sum()) for k in ('枠Q', '受け', '他')},
                 n_up_by_kind={k: int(((g.down_kind == k) & (g.d > EPS)).sum()) for k in ('枠Q', '受け', '他')})
        if ln == 'MB116_nonpep':
            dn = g[g.path == '下流'].sort_values(['d', 'mid'])
            o['molecules_down_path'] = [dict(d=round(r['d'], 3), kind=r['down_kind'], first_stage=r['first_stage'],
                                             s0_rr_none=round(r['rr_none'], 3), s0_rr_q=round(r['rr_q'], 3), s0_rr_own_d=round(r['rr_own_d'], 3))
                                        for _, r in dn.iterrows()]
        out['layers'][ln] = o
    L = out['layers']
    for f1, w in wts.items():
        out[f'Pc_r23_f1_{f1:.2f}'] = {c[2:]: round(sum(w[ln] * L[ln]['r23_path_mrr'][c[2:]] for ln in w), 5) for c in cols_r23}
        out[f'Pc_r24_f1_{f1:.2f}'] = {c[2:]: round(sum(w[ln] * L[ln]['r24_path_mrr'][c[2:]] for ln in w), 5) for c in cols_r24}
    pc = round(sum(wts[0.10][ln] * L[ln]['d'] for ln in wts[0.10]), 5)
    out['Pc'] = pc
    for key in ('Pc_r23_f1_0.10', 'Pc_r24_f1_0.10'):
        assert abs(sum(out[key].values()) - pc) < 1e-4, key
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'split.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
