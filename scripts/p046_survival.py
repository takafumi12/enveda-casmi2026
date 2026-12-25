"""PROP-046 g-B の追加 (10-12 司令、記述統計・判定なし): 攻め A+p4+q1q2 の PubChem 経路で、正解がどの段で消えるかを adduct の層別に数える (E180)。

段 (前の段を通った分子のうち次の段に残る割合 = 条件付き残存率、と全体の累積):
  ① 窓: 正解の中性質量が runner の窓 (中心 = adduct で直した中性質量の中央値、±10 ppm) に入る   — 全 1,572 (k100 の json の target)
  ② pass-2: pass-1 (ECFP4 部分の f·z) の上位 5,000 ∪ pop 上位 200 に正解が残る                 — g-B の標本 (層ごとの率、CPU の logits)
  ③ runner の list の上位 25 (素の順 z(f·z) + 0.25 pop)                                       — 全 1,572 (p044-g0 の t_pc100)
  ④ cell 15 の ICE+GL の並べ替えの後、merge が取る 5 本の範囲 (base の key を除いた PubChem list の上位 5) — 全 (PROP-033 の routes の A)
  ⑤ merge の後の v list (cell 17 の出力、lib_max の gate・枠・昇格) の上位 25 に正解                — 全 (p046_replay の A+p4+q1q2:v4)
  ⑥ 最終 (cell 19 の融合と GL の並べ替えの後) の上位 25 / 1 位                                 — 全 (同 A+p4+q1q2)
層: MH ([M+H]+ あり) / H2O / NH4 / Na / K / neg (負イオンだけ) — p046_gB.group_of と同じ規則
出力: experiments/evidence/p046-gB/survival.json・survival.csv
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p046_survival.py
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok  # noqa: E402

PAN = os.path.join(ROOT, 'data/processed/p033/panels')
E180 = ['e180_400', 'e180_rest1172']
EV = os.path.join(ROOT, 'experiments/evidence/p046-gB')
REP = os.path.join(ROOT, 'data/processed/p046/replay')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')


def group_of(adds):
    s = set(adds)
    for g, a in (('MH', '[M+H]+'), ('H2O', '[M-H2O+H]+'), ('NH4', '[M+NH4]+'), ('Na', '[M+Na]+')):
        if a in s:
            return g
    return 'K' if s == {'[M+K]+'} else 'neg' if all(x.endswith('-') for x in s) else 'other'


def _mk(s):
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def main():
    assert rdkit_version_ok()
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet'), columns=['molecule_id', 'adduct']) for p in E180])
    grp = te.groupby('molecule_id').adduct.agg(lambda x: group_of(list(x)))
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in E180]).set_index('molecule_id')
    k100 = {}
    for p in E180:
        k100.update(json.load(open(os.path.join(ROOT, 'data/processed/p044/g0/out', f'k100_{p}.json'))))
    pm = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p044-g0/per_molecule.parquet')).set_index('molecule_id')
    routes = pd.concat([pd.read_parquet(os.path.join(EV33, f'routes_{p}.parquet')) for p in E180])
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    var = pd.concat([pd.read_parquet(os.path.join(REP, p, 'p046_variants.parquet')) for p in E180])
    v4 = var[var.variant == 'A+p4+q1q2:v4'].set_index('molecule_id').smiles
    fin = var[var.variant == 'A+p4+q1q2'].set_index('molecule_id').smiles
    lists = {('v4', m): dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25) for m, s in v4.items()}
    lists.update({('fin', m): dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25) for m, s in fin.items()})
    with Pool(workers) as P:
        KEY = dict(P.map(_mk, sorted({x for l in lists.values() for x in l}), chunksize=64))
    rows = []
    for m in grp.index:
        tk = truth.at[m, 'key']
        M = ExactMolWt(Chem.MolFromSmiles(truth.at[m, 'smiles']))
        ppm = (k100[m]['target'] - M) / M * 1e6
        pc = list(routes.at[m, 'pc']); bk = set(routes.at[m, 'base'])
        pcs = [k for k in pc if k not in bk]
        pos4 = pcs.index(tk) + 1 if tk in pcs else None
        kv = [KEY[x] for x in lists[('v4', m)]]; kf = [KEY[x] for x in lists[('fin', m)]]
        t = pm.at[m, 't_pc100']
        rows.append(dict(molecule_id=m, layer=grp[m], ppm=ppm, s1_window=abs(ppm) <= 10,
                         s3_top25=bool(pd.notna(t) and t <= 25), s4_pos=pos4, s4_top5=bool(pos4 is not None and pos4 <= 5),
                         lib_lt09=bool(routes.at[m, 'lib_max'] < 0.9),
                         s5_v4_pos=(kv.index(tk) + 1) if tk in kv else None, s6_pos=(kf.index(tk) + 1) if tk in kf else None))
    df = pd.DataFrame(rows)
    df['s5_v4'] = df.s5_v4_pos.notna(); df['s6_top25'] = df.s6_pos.notna(); df['s6_top1'] = df.s6_pos == 1
    df['rr'] = np.where(df.s6_top25, 1.0 / df.s6_pos.fillna(1e9), 0.0)
    # ② は g-B の標本 (層ごとの率)。neg は追加の run (OUT/neg)
    gb = [pd.read_parquet(os.path.join(EV, 'per_molecule.parquet'))]
    if os.path.exists(os.path.join(EV, 'neg', 'per_molecule.parquet')):
        gb.append(pd.read_parquet(os.path.join(EV, 'neg', 'per_molecule.parquet')))
    gb = pd.concat(gb)
    gb = gb[gb.variant == 'orig'].copy()
    gb['layer'] = gb.molecule_id.map(grp)
    out, csv = {}, []
    for L, s in df.groupby('layer'):
        g = gb[gb.layer == L]
        n = len(s)
        st = dict(n=n, ppm_abs_max=round(float(s.ppm.abs().max()), 2),
                  s1_window=float(s.s1_window.mean()),
                  s2_pass2_sample=(float(g.in_pass2.fillna(False).astype(bool).mean()) if len(g) else None), n_sample=len(g),
                  s2_given_s1_sample=(float(g[g.in_window].in_pass2.fillna(False).astype(bool).mean()) if len(g) else None),
                  s3_top25=float(s.s3_top25.mean()), s3_top25_sample=(float((g.list_pos <= 25).mean()) if len(g) else None),
                  s4_top5=float(s.s4_top5.mean()), s4_top5_given_s3=float(s[s.s3_top25].s4_top5.mean()) if s.s3_top25.any() else None,
                  s5_v4=float(s.s5_v4.mean()), s5_given_s4=float(s[s.s4_top5].s5_v4.mean()) if s.s4_top5.any() else None,
                  lib_lt09=float(s.lib_lt09.mean()),
                  s6_top25=float(s.s6_top25.mean()), s6_given_s5=float(s[s.s5_v4].s6_top25.mean()) if s.s5_v4.any() else None,
                  s6_top1=float(s.s6_top1.mean()), mrr=float(s.rr.mean()))
        # 段ごとの落ち (累積の差)。② は標本の率を ① と ③ の間に置く (①→② と ②→③ に分ける)
        s2 = st['s2_pass2_sample'] if st['s2_pass2_sample'] is not None else st['s1_window']
        drops = {'1_window': 1 - st['s1_window'], '2_pass2': st['s1_window'] - s2, '3_top25': s2 - st['s3_top25'],
                 '4_merge_top5': st['s3_top25'] - st['s4_top5'], '5_merge_in_v4': st['s4_top5'] - st['s5_v4'],
                 '6_final_top25': st['s5_v4'] - st['s6_top25'], '6b_not_top1': st['s6_top25'] - st['s6_top1']}
        st['drops'] = {k: round(v, 3) for k, v in drops.items()}
        st['largest_drop'] = max(drops, key=drops.get)
        out[L] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}
        csv.append(dict(layer=L, **{k: v for k, v in out[L].items() if not isinstance(v, dict)}))
    # 参考: test の層の割合 (np-examples 250 分子、p046 で数えた値)
    out['_test_share_np_examples'] = dict(MH=210 / 250, neg=18 / 250, NH4=17 / 250, Na=3 / 250, H2O=2 / 250)
    json.dump(out, open(os.path.join(EV, 'survival.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    pd.DataFrame(csv).to_csv(os.path.join(EV, 'survival.csv'), index=False)
    df.to_parquet(os.path.join(EV, 'survival_per_molecule.parquet'), index=False)
    print(pd.DataFrame(csv).to_string())


if __name__ == '__main__':
    main()
