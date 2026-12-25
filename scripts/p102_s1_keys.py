"""PROP-102 段 1 (表の自作) の下ごしらえ (.venv、rdkit 2026.3.3、CPU 16 コアで ~15 分)。

(1) v2-pool (Ahmed casmi26-v2-pool の pool_meta、710,701 行) の全行の casmi.metric key → data/processed/p102/s1/pool_mkeys.npy (git 外)
(2) J ∪ H 抜き版 (jh) で除く key の集合 → data/processed/p102/s1/exclude_keys.parquet (git 外)
    = split_v2 の J の metric key ∪ H (data/processed/p096/h_set.parquet) — Q の学習 (p096_q_chain.sh: --exclude-keys h_set --drop-j-keys) と同じ
    ∪ 読む panel の正解 (E180 400・E180 rest1172・MB116・J-np 250) の key。panel の key は train には無いが (E180・MB116) COCONUT 由来の
    pool の行には居うるので、fragnet の decoy・derivation の親と found から除く (段 1 の assert「学習集合に J-np・E180・MB116 の正解 0」のため)
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_keys.py
"""
import os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
OUT = os.path.join(MAIN, 'processed/p102/s1')
PANELS = {'e180_400': 'processed/p033/panels/e180_400', 'e180_rest1172': 'processed/p033/panels/e180_rest1172',
          'mb116': 'processed/p033/panels/mb116', 'jnp': 'processed/p093/diag/jnp_c1/comp'}


def _keys(smis):
    return [metric.metric_key(s) or '' for s in smis]


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    f_pool = os.path.join(OUT, 'pool_mkeys.npy')
    if not os.path.exists(f_pool):
        smi = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles']).smiles.astype(str).tolist()
        ch = [smi[i:i + 2000] for i in range(0, len(smi), 2000)]
        with Pool(nw) as p:
            ks = [k for part in p.imap(_keys, ch, chunksize=1) for k in part]
        ks = np.array(ks, dtype=object)
        assert len(ks) == len(smi)
        n_none = int((ks == '').sum())
        print(f'pool の metric key {len(ks):,} 行 (失敗 {n_none})、{time.time() - t0:.0f}s', flush=True)
        assert n_none < 0.01 * len(ks), n_none
        np.save(f_pool, ks.astype('U14'))
    g = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet'), columns=['metric_key', 'fold'])
    rows = [(k, 'J') for k in set(g.query("fold == 'J'").metric_key)]
    rows += [(k, 'H') for k in set(pd.read_parquet(os.path.join(MAIN, 'processed/p096/h_set.parquet')).metric_key)]
    for pn, d in PANELS.items():
        t = pd.read_parquet(os.path.join(MAIN, d, 'truth.parquet'))
        ks = set(metric.metric_key(s) for s in t.smiles) - {None}
        assert len(ks) >= 0.98 * len(t), (pn, len(ks), len(t))
        rows += [(k, pn) for k in ks]
    X = pd.DataFrame(rows, columns=['metric_key', 'src']).dropna()
    X.to_parquet(os.path.join(OUT, 'exclude_keys.parquet'), index=False)
    print('除く key', X.metric_key.nunique(), X.src.value_counts().to_dict(), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
