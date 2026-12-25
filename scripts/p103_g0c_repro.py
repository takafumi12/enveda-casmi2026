"""PROP-103 段 0 gate 0-c の本番: train.parquet だけから Ahmed の fp_bits (10,226 bit) を作り直し、Jaccard を出す (線は ledger p103-rule)。
規則 = Ahmed の公開コード (MIT、v4b の code/casmi/structs.py の select_bits: 200,000 構造を default_rng(0) で抜き、頻度が [0.005, 0.995] の bit)
を、train 構造 (train.parquet の inchikey14 の初出順・最初の normalized_smiles、標準化なし) の raw FP (chem.raw_fingerprint) に当てる。
v2-pool のファイルは比較 (fp_bits.npy) と診断 (train_structs.parquet との行の一致) にだけ読む。
usage: scripts/run_limited.sh --cores 16 <venv>/bin/python scripts/p103_g0c_repro.py --tag fwd|r2026
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p103_g0c_rawfp as RF  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / 'experiments/evidence/p103-s0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', 14)))
    a = ap.parse_args()
    import rdkit
    t0 = time.time()
    tr = pd.read_parquet(RF.MR / 'data/raw/train.parquet', columns=['inchikey14', 'normalized_smiles'])
    st = tr.drop_duplicates('inchikey14', keep='first').reset_index(drop=True)
    assert len(st) > 0 and st['normalized_smiles'].notna().all()
    smis = st['normalized_smiles'].astype(str).tolist()
    chunks = [smis[i:i + 2000] for i in range(0, len(smis), 2000)]
    with Pool(a.workers, initializer=RF._init) as p:
        res = p.map(RF._work, chunks, chunksize=1)
    raw = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
    assert ok.all(), int((~ok).sum())     # Ahmed の process_smiles は失敗行を落とす。落ちる行があれば行順が変わるので止める
    RF._init()
    sys.path.insert(0, str(RF.CODE))
    from casmi import structs
    keep = structs.select_bits(raw)               # 既定 lo 0.005・hi 0.995・sample 200,000・seed 0
    ref = np.load(RF.V2 / 'fp_bits.npy')
    k, r = set(keep.tolist()), set(ref.tolist())
    ts = pd.read_parquet(RF.V2 / 'train_structs.parquet', columns=['inchikey14', 'smiles'])
    # 感度 (記述): seed・sample を変えると何 bit ずれるか (規則の境界の数を見る)
    sens = {}
    for seed, sample in [(1, 200000), (2, 200000), (0, 150000), (0, 275810)]:
        kk = set(structs.select_bits(raw, sample=sample, seed=seed).tolist())
        sens[f'seed{seed}_sample{sample}'] = dict(n=len(kk), jaccard=len(kk & r) / len(kk | r), extra=len(kk - r), missing=len(r - kk))
    out = dict(tag=a.tag, rdkit=rdkit.__version__, n_struct=len(st), n_keep=len(k), n_ref=len(r),
               jaccard=len(k & r) / len(k | r), extra=len(k - r), missing=len(r - k), exact_order=bool(np.array_equal(np.sort(keep), np.sort(ref))),
               diag_train_structs_same_rows=bool(len(ts) == len(st) and (ts['inchikey14'].values == st['inchikey14'].values).all()
                                                and (ts['smiles'].values == st['normalized_smiles'].values).all()),
               sensitivity=sens, secs=round(time.time() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f'g0c_repro_{a.tag}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
