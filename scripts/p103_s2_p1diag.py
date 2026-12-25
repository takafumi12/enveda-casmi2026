"""PROP-103 段 2: P1 で「同じ key の候補なのに engine 1 の特徴が変わる」原因を確かめる (配線か、pool の代表 SMILES の差か)。

仮説: pool_v1 と v2-pool は同じ key (IK14、stereo 除去・tautomer canonical) に別の代表 SMILES を持つ行があり、
FP (pool_fp) は SMILES から作るので、同じ key でも候補の FP が違う → cfp に依る列 (fz・ap・best_tan・fp_ll ...) が変わる。
検査:
 (1) pool 全体: 共通の key で SMILES が違う行の数・FP (packed) が違う行の数、その重なり
 (2) eval の腕 (P1) と基準 (PROP-100) の候補のうち同じ key の組で、候補ごとの列 'fz' (= cfp @ z、spectra と cfp だけの関数) が
     違う ⇔ SMILES (と FP) が違う、が全組で成り立つか (成り立てば配線の差ではない)
出力: --out の json (evidence)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_p1diag.py --out experiments/evidence/p103-s2/p1diag.json
"""
import argparse, glob, json, os, pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
D = os.path.realpath(os.path.join(WT, 'data'))
V2 = os.path.join(D, 'external/pub420/ds/casmi26-v2-pool')
V1 = os.path.join(D, 'processed/p103/s2/tables_v1/pool')


def load(d):
    fs = sorted(glob.glob(os.path.join(d, 'c*of*.pkl')))
    assert fs, d
    rec, cols = {}, None
    for f in fs:
        x = pickle.load(open(f, 'rb'))
        cols = x['meta']['cols']
        rec.update(x['rec'])
    return rec, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default=os.path.join(D, 'processed/p103/s2/e1/p1/eval/own'))
    ap.add_argument('--b', default=os.path.join(D, 'processed/p100/eval/own'))
    ap.add_argument('--panels', default='e180_400,mb116,jnp_c1')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = {}
    # (1) pool 全体
    m2 = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['key', 'smiles', 'pid'])
    m1 = pd.read_parquet(os.path.join(V1, 'pool_meta.parquet'), columns=['key', 'smiles', 'pid'])
    assert (m2['pid'].values == np.arange(len(m2))).all() and (m1['pid'].values == np.arange(len(m1))).all()
    assert m2['key'].is_unique and m1['key'].is_unique
    f2 = np.load(os.path.join(V2, 'pool_fp.npy'), mmap_mode='r'); f1 = np.load(os.path.join(V1, 'pool_fp.npy'), mmap_mode='r')
    b2 = np.load(os.path.join(V2, 'fp_bits.npy')); b1 = np.load(os.path.join(V1, 'fp_bits.npy'))
    assert np.array_equal(b2, b1)
    j = m2.merge(m1, on='key', suffixes=('_2', '_1'))
    p2 = j['pid_2'].values; p1 = j['pid_1'].values
    smi_diff = (j['smiles_2'].values != j['smiles_1'].values)
    fp_diff = np.zeros(len(j), bool)
    for s in range(0, len(j), 100000):
        fp_diff[s:s + 100000] = (np.asarray(f2[p2[s:s + 100000]]) != np.asarray(f1[p1[s:s + 100000]])).any(1)
    out['pool'] = dict(n_v2=len(m2), n_v1=len(m1), n_common_key=len(j), smiles_diff=int(smi_diff.sum()), fp_diff=int(fp_diff.sum()),
                       fp_diff_and_smiles_same=int((fp_diff & ~smi_diff).sum()), smiles_diff_and_fp_same=int((smi_diff & ~fp_diff).sum()),
                       examples=[dict(key=k, smiles_v2=s2, smiles_v1=s1) for k, s2, s1 in
                                 j.loc[smi_diff & fp_diff, ['key', 'smiles_2', 'smiles_1']].head(5).values.tolist()])
    print('pool', json.dumps(out['pool'], ensure_ascii=False)[:600], flush=True)
    smi_by_key2 = dict(zip(m2['key'], m2['smiles'])); smi_by_key1 = dict(zip(m1['key'], m1['smiles']))
    # (2) eval の候補の組
    out['panels'] = {}
    for p in a.panels.split(','):
        RA, ca = load(os.path.join(a.a, p)); RB, cb = load(os.path.join(a.b, p))
        assert ca == cb
        ifz = ca.index('fz'); ibt = ca.index('best_tan')
        n_pair = n_fz_diff = n_smi_diff = n_fz_diff_smi_same = n_smi_diff_fz_same = n_gen = 0
        n_bt_diff_smi_same = 0
        groups_fz = set()
        for k in sorted(set(RA) & set(RB)):
            ra, rb = RA[k], RB[k]
            ib = {kk: i for i, kk in enumerate(rb['key'])}
            for i, kk in enumerate(ra['key']):
                jb = ib.get(kk)
                if jb is None:
                    continue
                n_pair += 1
                pa, pb = int(ra['pid'][i]), int(rb['pid'][jb])
                if pa < 0 or pb < 0:  # 生成候補 (pool の外)
                    n_gen += 1
                    sd = ra['smiles'][i] != rb['smiles'][jb]
                else:
                    assert smi_by_key1[kk] == ra['smiles'][i] and smi_by_key2[kk] == rb['smiles'][jb], (p, k, kk)
                    sd = ra['smiles'][i] != rb['smiles'][jb]
                fd = abs(float(ra['M'][i, ifz]) - float(rb['M'][jb, ifz])) > 1e-5
                bd = abs(float(ra['M'][i, ibt]) - float(rb['M'][jb, ibt])) > 1e-5
                n_fz_diff += fd; n_smi_diff += sd
                n_fz_diff_smi_same += fd and not sd; n_smi_diff_fz_same += sd and not fd
                n_bt_diff_smi_same += bd and not sd
                if fd:
                    groups_fz.add(k)
        o = dict(n_pair=n_pair, n_gen_pair=n_gen, fz_diff=n_fz_diff, smiles_diff=n_smi_diff,
                 fz_diff_but_smiles_same=n_fz_diff_smi_same, smiles_diff_but_fz_same=n_smi_diff_fz_same,
                 best_tan_diff_but_smiles_same=n_bt_diff_smi_same, groups_with_fz_diff=len(groups_fz))
        out['panels'][p] = o
        print(p, json.dumps(o), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
