"""[PROP-103 段 1 O3O8] engine 2 の pool のうち train 以外の部分 (COCONUT bank ∪ BIO ∪ PCL) を、base と腕で engine の build_pool と
同じ規則で組み、行 (key) の差分を数える。差分 = 片方にだけある key + 両方にあるが SMILES・FP・mass のどれかが違う key。
engine の規則 (casmi_engine.py build_pool): co = COCONUT の行 → BIO のうち co の key に無い行 → PCL のうち (co ∪ 足した BIO) の key に無い行。
train の構造は (co ∪ BIO ∪ PCL) の key に無いものだけ train の SMILES で足される → 差分の key が train の key なら、片方では train の SMILES
から来る (p103_s1_e2paths.py の P1 で FP を比べる)。
出力: data/processed/p103/pooldiff/<tag>/{diff.npz (keys, mass), diff_score.npz (SMILES の表記だけの差を除く), arm_meta.pkl, base_meta.pkl}・experiments/evidence/p103-s1/pooldiff_<tag>.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s1_pooldiff.py --tag o38 \
         --base-coco <dir> --base-bio <dir> --base-pcl <dir> --arm-coco <dir> --arm-bio <dir> --arm-pcl <dir>
"""
import argparse, json, os, pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(os.path.realpath(ROOT / 'data'))
OUT = MAIN / 'processed/p103/pooldiff'
EV = ROOT / 'experiments/evidence/p103-s1'


def merged(coco, bio, pcl):
    parts = []
    for d, stem in ((coco, 'coco'), (bio, 'bio'), (pcl, 'pubchemlite')):
        d = Path(d)
        m = pickle.load(open(d / f'{stem}_meta.pkl', 'rb'))
        k = np.asarray(list(map(str, m['keys'])), dtype=object)
        s = np.asarray(list(m['smiles']), dtype=object)
        fp = np.load(d / f'{stem}_fp.npy', mmap_mode='r')
        ms = np.load(d / f'{stem}_mass.npy')
        assert len(k) == len(s) == len(fp) == len(ms) > 0, (d, len(k), len(fp), len(ms))
        parts.append((stem, k, s, fp, ms))
    rows = {}   # key -> (src, smiles, fp bytes, mass)
    n_add = {}
    for stem, k, s, fp, ms in parts:
        new = [i for i in range(len(k)) if k[i] not in rows] if stem != 'coco' else range(len(k))
        n = 0
        for i in new:
            if stem == 'coco' and k[i] in rows:
                continue   # bank の中の重複 (無いはず、数える)
            rows[k[i]] = (stem, s[i], bytes(np.asarray(fp[i])), float(ms[i]))
            n += 1
        n_add[stem] = n
    return rows, n_add


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    for side in ('base', 'arm'):
        for p in ('coco', 'bio', 'pcl'):
            ap.add_argument(f'--{side}-{p}', required=True)
    a = ap.parse_args()
    B, nb = merged(a.base_coco, a.base_bio, a.base_pcl)
    A, na = merged(a.arm_coco, a.arm_bio, a.arm_pcl)
    only_b = [k for k in B if k not in A]
    only_a = [k for k in A if k not in B]
    com = [k for k in B if k in A]
    d_smi = [k for k in com if B[k][1] != A[k][1]]
    d_fp = [k for k in com if B[k][2] != A[k][2]]
    d_ms = [k for k in com if abs(B[k][3] - A[k][3]) > 1e-6]
    d_src = [k for k in com if B[k][0] != A[k][0]]
    changed = sorted(set(d_fp) | set(d_ms))      # SMILES の表記だけの違いは FP・mass が同じなら engine の採点に効かない (list の SMILES の文字列は変わる)
    keys, mass = [], []
    for k in only_b:
        keys.append(k); mass.append(B[k][3])
    for k in only_a:
        keys.append(k); mass.append(A[k][3])
    for k in sorted(set(changed) | set(d_smi)):
        keys.append(k); mass.append(A[k][3])
        if abs(B[k][3] - A[k][3]) > 1e-6:
            keys.append(k); mass.append(B[k][3])
    od = OUT / a.tag
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / 'diff.npz', keys=np.asarray(keys, dtype=object), mass=np.asarray(mass, np.float64))
    # 採点に効く差分だけ (SMILES の表記だけ違う行を除く: FP・mass が同じなら engine の窓の候補と採点は同じ、list の文字列だけ変わる)
    sk = set(d_smi) - set(changed)
    sel = [i for i, k in enumerate(keys) if k not in sk]
    np.savez(od / 'diff_score.npz', keys=np.asarray([keys[i] for i in sel], dtype=object), mass=np.asarray([mass[i] for i in sel], np.float64))
    for nm, R in (('arm', A), ('base', B)):
        pickle.dump(dict(keys=list(R), smiles=[v[1] for v in R.values()]), open(od / f'{nm}_meta.pkl', 'wb'))
    src_pair = {}
    for k in d_src:
        p = f'{B[k][0]}→{A[k][0]}'
        src_pair[p] = src_pair.get(p, 0) + 1
    out = dict(tag=a.tag, n_base=len(B), n_arm=len(A), add_base=nb, add_arm=na, only_base=len(only_b), only_arm=len(only_a), common=len(com),
               common_smiles_diff=len(d_smi), common_fp_diff=len(d_fp), common_mass_diff=len(d_ms), common_src_changed=src_pair,
               common_smiles_diff_only=len(set(d_smi) - set(changed)),
               only_base_by_src={s: sum(B[k][0] == s for k in only_b) for s in ('coco', 'bio', 'pubchemlite')},
               only_arm_by_src={s: sum(A[k][0] == s for k in only_a) for s in ('coco', 'bio', 'pubchemlite')},
               n_diff_rows=len(keys), n_diff_rows_score=len(sel), args=vars(a))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / f'pooldiff_{a.tag}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'args'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
