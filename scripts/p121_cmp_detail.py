"""PROP-121 段 1 (c) の補助: A′ と a_out で集合・n_B・from_pc が違う分子が正解の key と関わるか (p117 の正解の骨格の PC の entry)。"""
import os, sys, json
import pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = os.path.join(R, 'data/processed'); A0 = os.path.join(PR, 'p121/a0')
out = {}
for lane in ['e180_400', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1']:
    A = pd.read_parquet(os.path.join(A0, 'A', f'{lane}.parquet')); O = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{lane}.parquet'))
    for D in (A, O): D['molecule_id'] = D.molecule_id.astype(str); D['key'] = D.key.astype(str)
    P = pd.read_parquet(os.path.join(A0, f'cmp_{lane}.parquet'))
    J = A.merge(O, on=['molecule_id', 'key'], suffixes=('', '_o'))
    fpc = J[J.from_pc != J.from_pc_o]
    ch = P[(P.n_add > 0) | (P.n_drop > 0)]
    r = dict(n_changed=len(ch), nB_diff_dist=(ch.n_B_A - ch.n_B_aout).value_counts().to_dict(),
             from_pc_diff_rows=len(fpc), from_pc_diff_is_truth=int(fpc.y.fillna(False).astype(bool).sum()),
             from_pc_A_minus_O=(fpc.from_pc.astype(int) - fpc.from_pc_o.astype(int)).value_counts().to_dict())
    # 集合が変わった分子で、正解は A′ / a_out の集合に入るか
    ys = O[O.y.fillna(False).astype(bool)][['molecule_id', 'key']]
    tin = []
    for m in ch.molecule_id:
        yk = set(ys[ys.molecule_id == m].key)
        a = set(A[(A.molecule_id == m) & A.A_a_inB].key); o = set(O[(O.molecule_id == m) & O.A_a_inB].key)
        tin.append((bool(yk & a), bool(yk & o)))
    r['truth_in_set_A_O'] = pd.Series([f'{x[0]}/{x[1]}' for x in tin]).value_counts().to_dict() if tin else {}
    if lane == 'mm2a_2':
        fz = J[(J.fz - J.fz_o).abs() > 1e-6]
        r['fz_diff'] = fz[['molecule_id', 'key', 'fz', 'fz_o', 'y']].astype(str).to_dict('records')
    out[lane] = r
print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
json.dump(out, open(os.path.join(R, 'experiments/evidence/p121-a0/a_prime_detail.json'), 'w'), ensure_ascii=False, default=str, indent=1)
