"""PROP-147 段 4 の smoke の記述 (addendum p147-rule-smk-a のレビュー 11-17 の推奨 R2・R4、判定には使わない)。
  R2: 5 欄は cell 0〜20 が同じ (A の表・list を書くのはセル 8・10・19) なので、欄どうしの A の表・list の差は無料の identity control。
      区画ごと・欄の対ごとに、smoke_cause と同じ比べ (A_a の |差| ≥ 4e-15・A_a_rank・A_a_inB・n_B・list の値) で違う分子を数え、
      既知の 2 源 (adduct の同点 / |lib| < 1e-9 の行の入れ替わり) に入るかを並べる
  R4: 欄ごとに、規則 2 の分子 (mismatch_cause.json の bad_mols) のうち submission の 1 位が δ_R の smoke と違う数 (LB の 1 分子 ≈ 0.008 と並べる)
→ experiments/evidence/p147-smoke/r2r4.json (分子の数と id だけ)
使い方: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/smoke_r2r4.py
"""
import itertools, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.argv = [sys.argv[0], 'p147b2']   # smoke_cause の関数を借りる (K は使わない関数だけ)
sys.path.insert(0, HERE)
import smoke_cause as SC  # noqa: E402
import smoke_final as SF  # noqa: E402

PR = SC.PR
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke')
KS = ('p147b2', 'p147b2o', 'p147b3n', 'p147b3c', 'p147ap')
LANES = ('mm2a_0', 'mm2a_1')
COLS = ['molecule_id', 'key', 'n_B', 'A_a', 'A_a_rank', 'A_a_inB', 'lib', 'lib_rank']


def wk(k, l):
    return os.path.join(PR, 'p147/smoke', k, l, 'kroot/kaggle/working')


def diff_mols(pa, pb):
    A = pd.read_parquet(os.path.join(pa, 'p121/A.parquet'), columns=COLS)
    B = pd.read_parquet(os.path.join(pb, 'p121/A.parquet'), columns=COLS)
    assert len(A) == len(B) and (A.molecule_id.values == B.molecule_id.values).all() and (A.key.values == B.key.values).all()
    a64, b64 = A.A_a.values.astype('float64'), B.A_a.values.astype('float64')
    bad = (np.abs(a64 - b64) >= SC.ABS) | (A.A_a_rank.values != B.A_a_rank.values) | (A.A_a_inB.values != B.A_a_inB.values) | (A.n_B.values != B.n_B.values)
    l0 = (A.lib_rank.values != B.lib_rank.values) & (np.abs(A.lib.values) < SC.NEAR0) & (np.abs(B.lib.values) < SC.NEAR0)
    m = set(A.molecule_id[bad].astype(str))
    for f in SC.JSONS:
        a, b = json.load(open(os.path.join(pa, f))), json.load(open(os.path.join(pb, f)))
        assert set(a) == set(b)
        m |= {str(x) for x in a if not SC.same_val(a[x], b[x])}
    return m, set(A.molecule_id[l0].astype(str))


def main():
    out = dict(prop='PROP-147', id='p147-smoke', rule='p147-rule-smk-a のレビューの推奨 R2・R4 (記述、判定に使わない)')
    r2 = {}
    for l in LANES:
        ties = SC.adduct_ties('new', l)   # 区画の入力は 5 欄で同じ (smoke_cause が参照と同じことを assert 済み)
        pairs = {}
        for k1, k2 in itertools.combinations(KS, 2):
            m, l0 = diff_mols(wk(k1, l), wk(k2, l))
            pairs[f'{k1}~{k2}'] = dict(n_mol=len(m), mols=sorted(m), unexplained=sorted(m - ties - l0))
        r2[l] = dict(n_adduct_tie_mols=len(ties), pairs=pairs,
                     all_explained=all(not v['unexplained'] for v in pairs.values()),
                     n_mol_range=[min(v['n_mol'] for v in pairs.values()), max(v['n_mol'] for v in pairs.values())])
    out['R2_cross_kernel'] = r2
    r4 = {}
    for k in KS:
        mc = json.load(open(os.path.join(EV, k, 'mismatch_cause.json')))
        r4[k] = {}
        for l in LANES:
            s_new = SF.sub(os.path.join(PR, 'p147/smoke', k, l)); s_ref = SF.sub(os.path.join(SF.REF, l))
            bm = mc['lanes'][l]['bad_mols']
            top1 = [m for m in bm if s_new[m].split(';')[0] != s_ref[m].split(';')[0]]
            r4[k][l] = dict(n_rule2_mols=len(bm), n_top1_diff_vs_dR=len(top1), mols_top1_diff=top1)
        r4[k]['sum_top1_diff'] = sum(r4[k][l]['n_top1_diff_vs_dR'] for l in LANES)
    out['R4_rule2_top1_vs_dR'] = r4
    json.dump(out, open(os.path.join(EV, 'r2r4.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p147 smoke r2r4] R2', {l: (v['n_mol_range'], v['all_explained']) for l, v in r2.items()},
          'R4', {k: (v['mm2a_0']['n_top1_diff_vs_dR'], v['mm2a_1']['n_top1_diff_vs_dR']) for k, v in r4.items()}, flush=True)


if __name__ == '__main__':
    main()
