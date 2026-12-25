"""PROP-054 段 2 (R-jsim): J-np の「PubChem だけの分子」の模擬で、攻めの PubChem runner の 25 本を作る (CPU のみ)。

- runner = b421 の code 3 (probe_core2、K = 25、pop 0.25・union 200)。p049_d1 と同じ呼び方 (PROP-044 の k25 の写し)
- FPNet は Ahmed A+B の代わりに fold-safe の `fpnet_fold0.pt` (同じ 10,226 bit、np-examples 265 構造を hold = J-np は学習外)
- PubChem だけの分子の模擬: 各 task の間だけ、正解の key (runner の chem.score_key) を pool の除外集合から外す
- 対象: J-np 250 のうち [M+H]+ を持つ分子。spectrum は p049 の sel_t0 (t0 抽出) の並び、runner と同じ先頭 16 本、窓の中心は中性質量の中央値
ICE/GL は回さない (arm に有利な向き = 上振れ側)。mf・pop は p054_mf.py --jsim、採点は p054_jscore.py。
出力: data/processed/p054/jsim/pc_lists.json (pc / pc_fz / pc_keys / fz_top / S / top_pop / target / truth_keys)
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p054_jsim.py
"""
import glob, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
POPDIR = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
FOLD0 = os.path.join(ROOT, 'data/external/fold-safe-fpnet/fpnet_fold0.pt')
K25 = os.path.join(ROOT, 'data/processed/p044/g0/k25')
OUT = os.path.join(ROOT, 'data/processed/p054/jsim')
MH = '[M+H]+'
os.environ.setdefault('CASMI_POP_DIR', POPDIR)
os.environ.setdefault('CASMI_POP_LAM', '0.25')
os.environ.setdefault('CASMI_POP_UNION', '200')
sys.path.insert(0, V3CODE)
sys.path.insert(0, K25)
sys.path.insert(0, HERE)
from p049_d1 import COLS, spectra_of        # noqa: E402  (読むだけ: runner と同じ spectrum の dict)


def probe_sim(task):
    """probe_one の前後で正解の key だけ pool の除外集合から外す (worker ごとの集合なので他の task に漏れない)。"""
    import probe_core2 as pc
    mid, target, z, tkeys = task
    pk = pc._W['pool_keys']
    removed = [k for k in tkeys if k in pk]
    for k in removed:
        pk.discard(k)
    try:
        return pc.probe_one((mid, target, z)), removed
    finally:
        for k in removed:
            pk.add(k)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    import torch
    import probe_core2 as pc
    from casmi import fpnet, chem
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    sel = pd.read_parquet(os.path.join(ROOT, 'data/processed/p049/sel_t0.parquet'))
    sel = sel[sel['set'] == 'J-np'].sort_values('qs_pos')
    urows = np.unique(sel['row'].to_numpy())
    tr = pq.read_table(os.path.join(ROOT, 'data/raw/train.parquet'), columns=COLS).take(urows).to_pandas()
    tr.index = urows
    df = tr.loc[sel['row'].to_numpy()].reset_index(drop=True)
    df['mid'] = sel['qid'].str.split(':').str[1].to_numpy()
    df['nm'] = chem.neutral_mass(df.precursor_mz.values.astype(np.float64), df.adduct.values)
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    tsmi = tm[tm.panel == 'J-np'].set_index('molecule_id').tsmi.to_dict()
    bank = fpnet.ModelBank([FOLD0], device='cpu')
    tasks, meta = [], {}
    for mid, sub in df.groupby('mid', sort=True):
        if MH not in set(sub.adduct.astype(str)):
            continue
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        target = float(np.median(nms))
        z = pc.molecule_logits(bank, spectra_of(sub)[:16])
        assert z is not None and np.isfinite(z).all() and np.abs(z).sum() > 0, mid
        tk = sorted({chem.score_key(s) for s in str(tsmi[mid]).split(',') if s} - {None})
        assert tk, f'{mid}: 正解の key が作れない'
        tasks.append((mid, target, z, tk))
        meta[mid] = dict(target=target, truth_keys=tk, n_spec=len(sub))
    del bank
    print(f'[p054 jsim] logits {len(tasks)} 分子 {time.time() - t0:.0f}s', flush=True)
    res, n_removed = {}, 0
    with get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8')), initializer=pc.init_worker,
                                  initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
        for k, ((mid, smis, fzs, keys, d), removed) in enumerate(P.imap_unordered(probe_sim, tasks, chunksize=1)):
            n_removed += bool(removed)
            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), top_pop=d.get('top_pop', 0.0),
                            n_window=d.get('n_window'), truth_in_pool=bool(removed), **meta[mid])
            if (k + 1) % 50 == 0:
                print(f'  {k + 1}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    n_in = sum(any(t in r['pc_keys'] for t in r['truth_keys']) for r in res.values())
    print(f'[p054 jsim] done {len(res)} 分子、正解が pool にあった {n_removed}、正解が 25 本に入る {n_in} ({time.time() - t0:.0f}s)', flush=True)
    assert len(res) == len(tasks) and n_in > 0
    json.dump(res, open(os.path.join(OUT, 'pc_lists.json'), 'w'))
    json.dump(dict(n_mol=len(res), n_truth_in_pool=n_removed, n_truth_in_list=n_in, secs=round(time.time() - t0, 1)),
              open(os.path.join(OUT, 'jsim_meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
