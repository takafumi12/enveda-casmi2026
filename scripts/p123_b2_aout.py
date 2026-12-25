"""PROP-123 (.venv、CPU): PROP-121 考察レビュー B2 (a_out の正解に依存した経路) が δ の判定の lane・学習の組の A の列にどれだけ入るかを数える。
経路 (scripts/p117_feat.py の probe): fz の順で KEY_CAP (1000) を越えた後の PC の entry は「正解の骨格に一致する entry」だけ通す (skm)。
  → (i) 正解の行の from_pc が 1 になる (C の特徴には入らない、FLAGS) (ii) その entry の fz が既知の key の entry より高いと正解の行の fz・fz_z・fz_gap が上がる
  (iii) 正解が既知の key でなければ cap の後でも正解が表に入る (所属が経路に依存)。A′ (scripts/p121_a.py、NB の定義) には経路が無い。
数え: 正解の行で rank_fz > KEY_CAP かつ from_pc (経路を通った正解の行)、うち集合 (A_a_inB) の中、うち lib > 0 (既知の key = 所属は経路に依らない)。
  9 lane は A′ (p121/a0/A) との列ごとの差も (C の特徴の列だけ)。→ experiments/evidence/p123-s0/b2_aout.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p123_b2_aout.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p116_r0 as R  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
CAP = R.KEY_CAP
COLS = ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'A_a', 'A_a_rank']
L9 = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2']
SRC = {l: f'p118/a_out/{l}.parquet' for l in L9 + ['j_c1', 'h']}
SRC.update(j_c1x='p123/a_out/j_c1x.parquet', h_c1pp='p123/a_out/h_c1.parquet')
USE = dict(j_c1='J-c1np の判定 (p120_feat が p118/a_out/j_c1 を J-np の 250 に絞る)', j_c1x='J-c1x の判定 (p122_aout の器)',
           h='学習 (p120/a_out/h と同じ経路)', h_c1pp='学習 (h_c1″)')


def main():
    jn = set(pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
    out = dict(prop='PROP-123', what='a_out の正解に依存した経路 (PROP-121 B2) の数え', key_cap=CAP, lanes={})
    for l, s in SRC.items():
        a = pd.read_parquet(os.path.join(PR, s))
        a['molecule_id'] = a.molecule_id.astype(str)
        if l == 'j_c1':
            a = a[a.molecule_id.isin(jn)]
        t = a[a.y]
        hit = t[(t.rank_fz > CAP) & t.from_pc]
        rec = dict(src=s, role=USE.get(l, '判定の 9 lane'), n_mol=int(a.molecule_id.nunique()), n_truth_rows=int(len(t)),
                   path_truth_rows=int(len(hit)), path_in_set=int(hit.A_a_inB.sum()), path_in_set_lib_gt0=int((hit.A_a_inB & (hit.lib > 0)).sum()),
                   path_mols=sorted(hit.molecule_id.unique().tolist()))
        if l in L9:
            ap = os.path.join(PR, 'p121/a0/A', f'{l}.parquet')
            A = pd.read_parquet(ap, columns=['molecule_id', 'key'] + COLS + ['from_pc', 'A_a_inB'])
            A['molecule_id'] = A.molecule_id.astype(str)
            M = a.merge(A, on=['molecule_id', 'key'], how='outer', suffixes=('', '_p'), indicator=True)
            rec['rows_only_aout'] = int((M._merge == 'left_only').sum()); rec['rows_only_Aprime'] = int((M._merge == 'right_only').sum())
            B = M[M._merge == 'both']
            diff = {}
            for c in COLS + ['from_pc']:
                x, y = B[c].astype(float).values, B[c + '_p'].astype(float).values
                d = ~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-6))
                if d.any():
                    diff[c] = dict(rows=int(d.sum()), truth_rows=int((d & B.y.values.astype(bool)).sum()), mols=int(B.molecule_id[d].nunique()))
            rec['diff_vs_Aprime'] = diff
            rec['set_add_Aprime'] = int((B.A_a_inB_p & ~B.A_a_inB).sum()); rec['set_drop_Aprime'] = int((~B.A_a_inB_p & B.A_a_inB).sum())
            rec['truth_set_change'] = int((B.y.astype(bool) & (B.A_a_inB_p != B.A_a_inB)).sum())
        out['lanes'][l] = rec
        print(l, {k: v for k, v in rec.items() if k not in ('path_mols',)}, flush=True)
    p = os.path.join(ROOT, 'experiments/evidence/p123-s0/b2_aout.json')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    print('->', p)


if __name__ == '__main__':
    main()
