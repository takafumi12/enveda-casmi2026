"""PROP-121 段 1 (c) の集計: A′ (data/processed/p121/a0/A/<lane>.parquet) と a_out (`p118-aout`) の差 (規則 rules.json health.A_prime)。

lane ごと: 分子の数・片側だけの行 (a_out の y の行 = cap の外の正解の骨格の entry は除いた後)・共通の行の特徴と A_a の |差| の最大・
n_B の差 (分子の数・差の分布)・集合 (A_a_inB の key) が変わる分子の数と、変わる key の数の分布・作れない分子。
出力: experiments/evidence/p121-a0/a_prime.json (集計だけ、分子ごとの表は data/processed/p121/a0/cmp_<lane>.parquet = git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p121_cmp.py --lanes e180_400,... [--tag smoke]
"""
import argparse, json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
A0 = os.path.join(PR, 'p121/a0')
EV = os.path.join(ROOT, 'experiments/evidence/p121-a0')
FEATS = ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq',
         'ctx_libmax', 'f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc', 'A_a']


def cmp_lane(lane, tag):
    sfx = '_' + tag if tag else ''
    A = pd.read_parquet(os.path.join(A0, 'A', f'{lane}{sfx}.parquet'))
    meta = json.load(open(os.path.join(A0, 'A', f'{lane}{sfx}_meta.json')))
    O = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{lane}.parquet'))
    for D in (A, O):
        D['molecule_id'] = D.molecule_id.astype(str); D['key'] = D.key.astype(str)
    mols = sorted(set(A.molecule_id))
    O = O[O.molecule_id.isin(mols)]
    J = A.merge(O, on=['molecule_id', 'key'], how='outer', suffixes=('', '_o'), indicator=True)
    only_A = J[J._merge == 'left_only']; only_O = J[J._merge == 'right_only']; both = J[J._merge == 'both']
    r = dict(mols=len(mols), mols_aout=int(O.molecule_id.nunique()), rows_A=int(len(A)), rows_aout=int(len(O)),
             only_A=int(len(only_A)), only_aout=int(len(only_O)), only_aout_y=int(only_O.y_o.fillna(False).astype(bool).sum()) if 'y_o' in only_O else None,
             mols_with_row_diff=int(pd.concat([only_A.molecule_id, only_O.molecule_id]).nunique()))
    dif = {}
    for c in FEATS:
        x = both[c].astype(float).values; y = both[c + '_o'].astype(float).values
        d = np.abs(x - y)
        dif[c] = dict(max=float(np.nanmax(d)) if len(d) else 0.0, n_gt_1e6=int((d > 1e-6).sum()),
                      mols=int(both.molecule_id[d > 1e-6].nunique()))
    r['diff'] = dif
    nA = A.groupby('molecule_id').n_B.first(); nO = O.groupby('molecule_id').n_B.first()
    dn = (nA - nO.reindex(nA.index)).dropna()
    r['n_B'] = dict(mols_diff=int((dn != 0).sum()), mean_diff=float(dn.mean()), min=float(dn.min()), max=float(dn.max()),
                    median_A=float(nA.median()), median_aout=float(nO.median()))
    sA = A[A.A_a_inB].groupby('molecule_id').key.agg(set); sO = O[O.A_a_inB].groupby('molecule_id').key.agg(set)
    per = []
    for m in mols:
        a = sA.get(m, set()); o = sO.get(m, set())
        per.append(dict(molecule_id=m, n_set_A=len(a), n_set_aout=len(o), n_add=len(a - o), n_drop=len(o - a),
                        n_B_A=int(nA.get(m, -1)), n_B_aout=int(nO.get(m, -1)) if m in nO.index else -1))
    P = pd.DataFrame(per)
    ch = P[(P.n_add > 0) | (P.n_drop > 0)]
    r['set'] = dict(mols_changed=int(len(ch)), frac_changed=round(len(ch) / max(1, len(P)), 4),
                    changed_with_nB_diff=int((ch.n_B_A != ch.n_B_aout).sum()),
                    n_add_median=float(ch.n_add.median()) if len(ch) else 0.0, n_add_max=int(ch.n_add.max()) if len(ch) else 0)
    r['cannot'] = meta['cannot']; r['n_tasks'] = meta['n_tasks']; r['core_secs_per_mol'] = meta['core_secs_per_mol']
    P.to_parquet(os.path.join(A0, f'cmp_{lane}{sfx}.parquet'), index=False)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    out = {}
    for lane in a.lanes.split(','):
        out[lane] = cmp_lane(lane, a.tag)
        print(lane, json.dumps({k: v for k, v in out[lane].items() if k != 'diff'}, ensure_ascii=False), flush=True)
        print('   diff>1e-6:', {c: (v['n_gt_1e6'], round(v['max'], 6)) for c, v in out[lane]['diff'].items() if v['n_gt_1e6']}, flush=True)
    os.makedirs(EV, exist_ok=True)
    fn = os.path.join(EV, f'a_prime{"_" + a.tag if a.tag else ""}.json')
    json.dump(dict(rule='experiments/evidence/p121-rule/rules.json health.A_prime', lanes=out), open(fn, 'w'), indent=1, ensure_ascii=False)
    print('->', fn)


if __name__ == '__main__':
    main()
