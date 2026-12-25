"""PROP-149 の smoke (p149-smoke) の答えの一致の不一致 (mm2a の p121/A.parquet) を §6.2 の規則 1〜3 で切り分ける。

規則 (PROP doc §6.2、切り分けの前に固定):
  1. NB のセルの source が参照 (δ_R の smoke の NB 87bea85b) と違うのは cell 1 (markdown) と足した P1 のセルだけ
     (版 1 は末尾のセル 57、F1 版 (2026-11-15) は段の健全性の前のセル 56。足したセルを除いた並びで比べる)
  2. A の表で W′ を超える差 (A_a の |差| ≥ 4e-15・A_a_rank・A_a_inB・n_B) のある分子が全部、既知の 2 源
     (同じ極性で最多の adduct が同点の分子 / |lib| < 1e-9 の行の順の入れ替わりがある分子) のどちらかに入る
  3. その分子が区画の 2% 以下
読むもの (書き換えない): data/processed/{p136/smoke_d,p149/smoke}/<区画>/ の run.json の NB・kroot/kaggle/working/p121/A.parquet・
  入力の test.parquet
→ experiments/evidence/<EV>/mismatch_cause.json (分子の数と id だけ。SMILES・値の表は書かない)
使い方: smoke_cause.py [<新の smoke の dir (data/processed の下、既定 p149/smoke)> <evidence の名前 (既定 p149-smoke)>]
  F1 版: smoke_cause.py p149/smoke2 p149-smoke2
"""
import collections, hashlib, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
_A = sys.argv[1:]
EV = os.path.join(ROOT, 'experiments/evidence', _A[1] if len(_A) > 1 else 'p149-smoke')
RUNS = {'ref': 'p136/smoke_d', 'new': _A[0] if _A else 'p149/smoke'}
LANES = ['visible', 'mm2a_0', 'mm2a_1']
ABS, NEAR0, MOL_LINE = 4e-15, 1e-9, 0.02


def wk(r, l):
    return os.path.join(PR, RUNS[r], l, 'kroot/kaggle/working')


def nb_cells(r, l):
    nb = json.load(open(json.load(open(os.path.join(PR, RUNS[r], l, 'run.json')))['nb']))
    return [(c['cell_type'], hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12], ''.join(c['source'])[:15]) for c in nb['cells']]


def adduct_ties(r, l):
    te = pd.read_parquet(os.path.join(PR, RUNS[r], l, 'kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'),
                         columns=['molecule_id', 'ionization_mode', 'adduct'])
    out = set()
    for m, g in te.groupby('molecule_id', sort=False):
        for _, h in g.groupby('ionization_mode'):
            v = collections.Counter(h.adduct).most_common()
            if len(v) > 1 and v[0][1] == v[1][1]:
                out.add(str(m))
    return out


def main():
    out = dict(prop='PROP-149', id='p149-smoke', what='答えの一致の A の表の不一致 (mm2a) の切り分け (§6.2 の規則 1〜3)',
               params=dict(abs=ABS, near0=NEAR0, mol_line=MOL_LINE), runs=RUNS)
    lanes = {}
    for l in LANES:
        c_ref, c_new = nb_cells('ref', l), nb_cells('new', l)
        ins = [i for i, c in enumerate(c_new) if c[0] == 'code' and c[2].startswith('# [PROP-149] P1')]
        cw = [c for i, c in enumerate(c_new) if i not in ins]   # 足した P1 のセルを除いた並び
        n = min(len(c_ref), len(cw))
        diff = [i for i in range(n) if c_ref[i][:2] != cw[i][:2]] + list(range(n, max(len(c_ref), len(cw))))
        r1 = (len(ins) == 1 and len(c_new) == len(c_ref) + 1 and set(diff) <= {1} and c_new[1][0] == 'markdown')
        A = pd.read_parquet(os.path.join(wk('ref', l), 'p121/A.parquet'), columns=['molecule_id', 'key', 'n_B', 'A_a', 'A_a_rank', 'A_a_inB', 'lib', 'lib_rank'])
        B = pd.read_parquet(os.path.join(wk('new', l), 'p121/A.parquet'), columns=A.columns.tolist())
        assert len(A) == len(B) and (A.molecule_id.values == B.molecule_id.values).all() and (A.key.values == B.key.values).all(), '行の並びが違う'
        a64, b64 = A.A_a.values.astype('float64'), B.A_a.values.astype('float64')
        bad = (np.abs(a64 - b64) >= ABS) | (A.A_a_rank.values != B.A_a_rank.values) | (A.A_a_inB.values != B.A_a_inB.values) | (A.n_B.values != B.n_B.values)
        bad_mols = set(A.molecule_id[bad].astype(str))
        l0 = (A.lib_rank.values != B.lib_rank.values) & (np.abs(A.lib.values) < NEAR0) & (np.abs(B.lib.values) < NEAR0)
        lib0_mols = set(A.molecule_id[l0].astype(str))
        lib_other = (A.lib_rank.values != B.lib_rank.values) & ~l0
        ties = adduct_ties('new', l)
        assert ties == adduct_ties('ref', l), '区画の入力が参照と違う'
        unexplained = sorted(bad_mols - ties - lib0_mols)
        n_mol = int(A.molecule_id.nunique())
        r2 = len(unexplained) == 0
        r3 = len(bad_mols) <= MOL_LINE * n_mol
        lanes[l] = dict(n_cells=dict(ref=len(c_ref), new=len(c_new)), p1_cell=ins, cell_diff_without_p1=diff, rule1=bool(r1),
                        n_mol=n_mol, n_rows=int(len(A)), bad_rows=int(bad.sum()), bad_mols=sorted(bad_mols),
                        adduct_tie_mols=sorted(ties), lib0_swap_mols=len(lib0_mols), lib_rank_diff_not_near0_rows=int(lib_other.sum()),
                        bad_mols_in_tie=sorted(bad_mols & ties), bad_mols_in_lib0=sorted(bad_mols & lib0_mols),
                        unexplained=unexplained, rule2=bool(r2), bad_mol_frac=round(len(bad_mols) / n_mol, 4), rule3=bool(r3),
                        A_a_max_abs=float(np.abs(a64 - b64).max()))
    out['lanes'] = lanes
    out['pass_'] = all(v['rule1'] and v['rule2'] and v['rule3'] for v in lanes.values())
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'mismatch_cause.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({l: {k: v for k, v in d.items() if k not in ('adduct_tie_mols',)} for l, d in lanes.items()}, ensure_ascii=False))
    print('pass_', out['pass_'])
    sys.exit(0 if out['pass_'] else 1)


if __name__ == '__main__':
    main()
