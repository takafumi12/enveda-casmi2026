"""PROP-065 (info): GLACIER を良くしたときに MRR がどれだけ動きうるか (天井と交換レート) を自前 J で試算する。学習なし・CPU。

材料は PROP-003 の保存物 (A v2 の上位 25 = cand_table の in_rerank、公式 GLACIER の点 = sims_spec の main・自前 cosine 定義)。
[M+H]+ の spectrum を持つ分子だけ (攻めの GL と同じ)、並べ替えは攻めの cell 19 と同じ gl_fuse.rerank_multi([{}, GL], [1, 1])。
arm:
  base   = A v2 の順 / gl = 公式 GL で同式群を並べ替え (今の部品)
  oracle = 正解を同式群の先頭の枠へ (同式の並べ替えで取れる上限)
  shift_d = 正解の GL の点だけを d × (list 内の GL の SD) 上げた GL で並べ替え (= GL の判別が良くなった場合の模擬)
指標: MRR@25 (自然被覆、正解が上位 25 に無ければ 0)・同式の対の正答率 (正解 vs list 内の同式の他候補、両方に点があるもの)。
層: J-np (94% が MSG の構造 = 公式 GL が学習で見た) / J-alt の MSG 外 / MSG 内。
出力: experiments/evidence/p065-s1/ceiling.json・ceiling_per_molecule.parquet
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p065_ceiling.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.append(os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier'))
import gl_fuse  # noqa: E402  (攻めの Dataset の関数そのもの)
from casmi.metric import paired_delta_ci  # noqa: E402

P3 = os.path.join(ROOT, 'data/processed/p003')
EV = os.path.join(ROOT, 'experiments/evidence/p065-s1')
SHIFTS = [0.25, 0.5, 1.0]


def main():
    cand = pd.read_parquet(os.path.join(P3, 'cand_table.parquet'))
    st = pd.read_parquet(os.path.join(P3, 'spectra_table.parquet'))
    ss = pd.read_parquet(os.path.join(P3, 'sims_spec.parquet'))
    mm = pd.read_parquet(os.path.join(P3, 'mol_msg.parquet')).set_index('qid')
    ss = ss[(ss.variant == 'main') & (ss.model == 'gl')]
    st = st[st.covered & (st.adduct == '[M+H]+')]
    mh_rows = st.groupby('qid').row.agg(list)
    assert len(mh_rows) > 500, f'[M+H]+ を持つ分子が少なすぎる ({len(mh_rows)})'
    recs, empty = [], []
    for q, rows in mh_rows.items():
        c = cand[(cand.qid == q) & cand.in_rerank].sort_values('a_pos')
        if len(c) == 0:     # 窓内に候補が無い分子 (全 arm で rr 0)
            empty.append(q)
            recs.append(dict(qid=q, panel=q.split(':')[0], in_msg=bool(mm.at[q, 'in_msg']), truth_in25=False, grp_n=0, pairs=0,
                             pair_win=np.nan, **{f'rr_{a}': 0.0 for a in ['base', 'gl', 'oracle'] + [f'shift{d}' for d in SHIFTS]},
                             **{f'pair_win_shift{d}': np.nan for d in SHIFTS}))
            continue
        smis, base, forms = c.smiles.tolist(), c.a_score.astype(float).tolist(), c.formula.tolist()
        g = ss[(ss.qid == q) & ss.row.isin(rows)].merge(c[['pidx', 'smiles']], on='pidx')
        gl = g.groupby('smiles').sim.apply(lambda s: float(s[np.isfinite(s)].mean()) if np.isfinite(s).any() else None).to_dict()
        assert any(v is not None for v in gl.values()), f'{q}: GL の点が 0 件'
        ti = [i for i, t in enumerate(c.is_truth) if t]
        rec = dict(qid=q, panel=q.split(':')[0], in_msg=bool(mm.at[q, 'in_msg']), truth_in25=bool(ti))

        def rr(order):
            if not ti:
                return 0.0
            p = order.index(ti[0]) + 1
            return 1.0 / p if p <= 25 else 0.0

        def rerank(sc):
            return gl_fuse.rerank_multi(smis, smis, base, forms, [{}, sc], [1.0, 1.0], top_n=len(smis))
        rec['rr_base'] = rr(list(range(len(smis))))
        rec['rr_gl'] = rr(rerank(gl))
        # 同式群の情報 (正解の群)
        if ti:
            t = ti[0]
            grp = [i for i, f in enumerate(forms) if f == forms[t]]
            rec['grp_n'] = len(grp)
            order_o = list(range(len(smis)))
            if len(grp) >= 2:     # 正解を群の先頭の枠へ、他は相対順のまま後ろへ
                rest = [i for i in grp if i != t]
                for slot, j in zip(grp, [t] + rest):
                    order_o[slot] = j
            rec['rr_oracle'] = rr(order_o)
            vals = [gl.get(smis[i]) for i in grp]
            tv = gl.get(smis[t])
            others = [v for i, v in zip(grp, vals) if i != t and v is not None]
            rec['pairs'] = len(others) if tv is not None else 0
            rec['pair_win'] = float(np.mean([tv > v for v in others])) if tv is not None and others else np.nan
            sd = np.nanstd([v for v in gl.values() if v is not None]) or 1e-6
            for d in SHIFTS:
                g2 = dict(gl)
                if tv is not None:
                    g2[smis[t]] = tv + d * sd
                rec[f'rr_shift{d}'] = rr(rerank(g2))
                rec[f'pair_win_shift{d}'] = float(np.mean([g2[smis[t]] > v for v in others])) if tv is not None and others else np.nan
        else:
            rec.update(grp_n=0, rr_oracle=0.0, pairs=0, pair_win=np.nan, **{f'rr_shift{d}': 0.0 for d in SHIFTS},
                       **{f'pair_win_shift{d}': np.nan for d in SHIFTS})
        recs.append(rec)
    assert len(empty) < 0.05 * len(mh_rows), f'候補 0 の分子が多すぎる: {len(empty)}'
    df = pd.DataFrame(recs)
    os.makedirs(EV, exist_ok=True)
    df.to_parquet(os.path.join(EV, 'ceiling_per_molecule.parquet'), index=False)

    def delta(d, a, b):
        m, (lo, hi) = paired_delta_ci(d[f'rr_{a}'].to_numpy(), d[f'rr_{b}'].to_numpy())
        return dict(d=round(m, 4), ci=[round(lo, 4), round(hi, 4)], n_up=int((d[f'rr_{b}'] > d[f'rr_{a}']).sum()),
                    n_down=int((d[f'rr_{b}'] < d[f'rr_{a}']).sum()))
    out = {'n_empty_window': len(empty)}
    for name, sel in (('J-np', df.panel == 'J-np'), ('J-alt_msg_out', (df.panel == 'J-alt') & ~df.in_msg),
                      ('J-alt_msg_in', (df.panel == 'J-alt') & df.in_msg)):
        d = df[sel]
        pw = d[d.pairs > 0]
        out[name] = dict(
            n_mol=len(d), truth_in25=round(float(d.truth_in25.mean()), 3),
            exposure=dict(n_truth_grp_ge2=int((d.grp_n >= 2).sum()), n_pairs_mol=len(pw)),
            mrr={a: round(float(d[f'rr_{a}'].mean()), 4) for a in ['base', 'gl', 'oracle'] + [f'shift{s}' for s in SHIFTS]},
            pair_win={'gl': round(float(pw.pair_win.mean()), 3), **{f'shift{s}': round(float(pw[f'pair_win_shift{s}'].mean()), 3) for s in SHIFTS}},
            d_gl_vs_base=delta(d, 'base', 'gl'), d_oracle_vs_gl=delta(d, 'gl', 'oracle'),
            **{f'd_shift{s}_vs_gl': delta(d, 'gl', f'shift{s}') for s in SHIFTS})
    json.dump(out, open(os.path.join(EV, 'ceiling.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
