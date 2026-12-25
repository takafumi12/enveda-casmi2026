"""[PROP-103 段 1] engine 2 (casmi_engine.py) が pool を「質量窓の外」で読む経路を、pool の群の差分の行について数える。

engine 2 の pool の読み方 (p097_commit の casmi_engine.py を grep して確かめた):
  (P0) pool 全体の統計 (bit の頻度・IDF・正規化・prior) は無い。pool の配列は fp / mass / keys / smiles / k2i / n0 だけで、
       読むのは pool_window (±PPM_WIN 10 ppm、0 件なら ±30 ppm) と index での参照だけ
  (P1) library の構造 → pool の行 (L["row_p"] = k2i[ik])。analog の特徴 (_analog_feats・blk_base) が analog の構造の FP を pool から読み、
       analog は target ±ANALOG_WIN 200 Da の library の代表から来る → 差分の key が library (train) の key なら、窓の外でも
       「その train 構造の FP を pool のどの行 (BIO / PCL / train の SMILES) から取るか」が変わりうる
  (P2) _p85_pool: 枠の 25 本の注入は key が pool にあれば飛ばす → 差分の key が枠の 25 本の key と同じなら注入の行が変わる
この script は差分の行について (P1) library の key との共通と、共通なら base と腕で FP が同じか、(P2) 枠の 25 本の key との共通を数える。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s1_e2paths.py --diff <npz: keys, mass> --tag o7 \
         --arm-meta <腕の bio_meta.pkl 等> [--base-meta <base で同じ key を出す meta>...]
出力: experiments/evidence/p103-s1/e2paths_<tag>.json
"""
import argparse, json, os, pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
MAIN = Path(os.path.realpath(ROOT / 'data'))
LIBS = {'e180_400': MAIN / 'processed/p033/panels/e180_400/train.parquet',
        'mb116': MAIN / 'processed/p033/panels/mb116/train.parquet',
        'jnp_c1': MAIN / 'processed/p093/diag/jnp_c1/comp/train.parquet',
        'full_train': MAIN / 'raw/train.parquet'}
PCQ = {'e180_400': MAIN / 'processed/p102/replay/cands/e180_400/pc_q.json',
       'mb116': MAIN / 'processed/p102/replay/cands/mb116/pc_q.json'}
FPBITS = MAIN / 'processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates/fp_bits.npy'


def meta_map(path, keys):
    m = pickle.load(open(path, 'rb'))
    return {k: s for k, s in zip(m['keys'], m['smiles']) if k in keys}


def main():
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    from casmi.channels.pubfp import fingerprints_pub
    ap = argparse.ArgumentParser()
    ap.add_argument('--diff', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arm-meta', required=True, help='腕の pool で差分の key を出す meta (keys・smiles)')
    ap.add_argument('--base-meta', action='append', default=[], help='base の pool で同じ key を先に出す meta (順に優先)')
    a = ap.parse_args()
    z = np.load(a.diff, allow_pickle=True)
    K = set(map(str, z['keys']))
    assert K
    bits = np.load(FPBITS)
    out = dict(tag=a.tag, n_diff=len(K), p0_pool_wide_stats='なし (casmi_engine.py の grep: pool は窓と index の参照だけ)', p1={}, p2={})
    shared = set()
    for name, p in LIBS.items():
        assert p.exists(), p
        t = pq.read_table(p, columns=['inchikey14']).column('inchikey14')
        hit = sorted(K & set(pc.unique(t).to_pylist()))
        out['p1'][name] = hit
        shared |= set(hit)
    arm = meta_map(a.arm_meta, shared)
    base = {}
    for bm in a.base_meta:
        for k, s in meta_map(bm, shared).items():
            base.setdefault(k, ('meta:' + Path(bm).parent.name, s))
    if shared:
        t = pq.read_table(LIBS['full_train'], columns=['inchikey14', 'normalized_smiles'])
        t = t.filter(pc.is_in(t['inchikey14'], value_set=pa.array(sorted(shared)))).to_pandas().drop_duplicates('inchikey14')
        for k, s in zip(t.inchikey14, t.normalized_smiles):
            base.setdefault(k, ('train', s))
    fpc = {}
    for k in sorted(shared):
        assert k in arm and k in base, (k, k in arm, k in base)
        fa = fingerprints_pub([arm[k]], bits, workers=1)
        fb = fingerprints_pub([base[k][1]], bits, workers=1)
        fpc[k] = dict(arm_smiles=arm[k], base_src=base[k][0], base_smiles=base[k][1],
                      fp_equal=bool(np.array_equal(fa, fb)), bit_diff=int(np.unpackbits(fa ^ fb).sum()))
    out['p1_fp'] = fpc
    for name, p in PCQ.items():
        assert p.exists(), p
        d = json.load(open(p))
        ks = {k for v in d.values() for k in v.get('pc_keys', [])}
        assert ks
        out['p2'][name] = sorted(K & ks)
    ev = ROOT / 'experiments/evidence/p103-s1'
    ev.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ev / f'e2paths_{a.tag}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(dict(p1={k: len(v) for k, v in out['p1'].items()}, p1_fp={k: v['fp_equal'] for k, v in fpc.items()},
                          p2={k: len(v) for k, v in out['p2'].items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
