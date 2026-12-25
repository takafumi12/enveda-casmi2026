"""PROP-103 段 2 I9 の下ごしらえ: PROP-102 の表の builder (p102_s1_fragnet.py・p102_s1_derivation.py) を pool_v1 に当てるための
P103_S1 の dir (data/processed/p103/s2/p102s1_v1/) を作る (.venv、rdkit 2026.3.3、CPU 数分)。

- pool_mkeys.npy = tables_v1 の pool_meta の key 列 (pool_v1 の key = casmi.metric.metric_key)。無作為 5,000 行で metric_key(smiles) と
  一致を assert (train の行は SMILES を train の最小 sid の表記に替えているので、key が SMILES から作り直せることも見る)
- exclude_keys.parquet = PROP-102 の除く key (J ∪ H ∪ 読む panel の正解、pool に依らない) への symlink (main の実体を resolve)
- pool_skel.npy は p102_s1_derivation.py が初回に P103_S1 に作る (v2 の cache を使い回さない)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p102prep.py
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    out = MR / 'data/processed/p103/s2/p102s1_v1'
    out.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(MR / 'data/processed/p103/s2/tables_v1/pool/pool_meta.parquet', columns=['key', 'smiles'])
    k = pm.key.astype(str).values
    assert (k != '').all() and len(set(k)) == len(k), 'pool_v1 の key に空か重複がある'
    rng = np.random.default_rng(0)
    smp = rng.choice(len(pm), 5000, replace=False)
    agree = float(np.mean([metric_key(pm.smiles.iat[i]) == k[i] for i in smp]))
    assert agree >= 0.999, f'key 列と metric_key(smiles) の一致 {agree}'
    np.save(out / 'pool_mkeys.npy', k.astype('U14'))
    src = (MR / 'data/processed/p102/s1/exclude_keys.parquet').resolve()
    dst = out / 'exclude_keys.parquet'
    if not dst.is_symlink():
        dst.symlink_to(src)
    # v2 の pool_mkeys の型に揃っているか (p102_s1_keys.py の出力と同じ dtype)
    v2 = np.load(MR / 'data/processed/p102/s1/pool_mkeys.npy', allow_pickle=True)
    info = dict(n=len(k), key_vs_metric_key_sample5000=agree, v2_pool_mkeys_dtype=str(v2.dtype), v1_dtype=str(np.load(out / 'pool_mkeys.npy', allow_pickle=True).dtype),
                n_exclude=int(len(pd.read_parquet(dst))))
    json.dump(info, open(ROOT / 'experiments/evidence/p103-s2/p102prep_v1.json', 'w'), indent=1)
    print(info)


if __name__ == '__main__':
    main()
