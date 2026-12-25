"""PROP-103 段 2 I10: engine 1 の cell 10 (pool の知名度の並べ替え) が読む pool_lsid・pool_lpmid を、pool の行順に自前で作る。

元 (dmitrii の casmi26-pubchem-popularity-prior の pool_*、v2-pool の行順) は pool の SMILES の標準 InChIKey の connectivity block で
PubChem の CID に当て、block を共有する CID の SID・PMID の数を足して log1p。自前は O1O2 (p103-s1-o12) と同じ部品:
自前の pubchem_idx (scripts/p006_build_pubchem.py、CID-SMILES から、stereo を除いた SMILES で束ねる) と自前の pop.npy
(scripts/p035_build_pop.py = log1p(ΣSID) + log1p(ΣPMID)、束の行順) を casmi.popularity.PopLookup で pool の SMILES に引く
(±1 ppm の窓 → hform 一致 → 標準化 SMILES の一致、無ければ metric key の一致、複数なら max)。引けない行は 0 (元も 0 = 記録なし)。
cell 10 は和 pool_lsid + pool_lpmid だけを使う → pool_lsid = pop、pool_lpmid = 0 (O1O2 の pc_* と同じ置き方)。
--which v2 は v2-pool の行で元と並べる記述 (引けた割合・両方 > 0 の行の Spearman・差の分位、線に入れない)。
出力: data/processed/p103/s2/tables_<which>/pop/{pool_lsid.npy,pool_lpmid.npy} (float16)、experiments/evidence/p103-s2/pop_<which>.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s2_pop.py --which v1|v2
"""
import argparse, json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
sys.path.insert(0, str(ROOT / 'src'))
S2 = MR / 'data/processed/p103/s2'
EV = ROOT / 'experiments/evidence/p103-s2'
DMI = MR / 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'
T0 = time.time()
_PL = {}


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def _pl():
    if not _PL:
        from casmi.popularity import PopLookup
        from casmi.pubchem import PubChemIndex
        _PL['pl'] = PopLookup(PubChemIndex(MR / 'data/processed/pubchem_idx'), np.load(MR / 'data/processed/pubchem_pop/pop.npy', mmap_mode='r'))
    return _PL['pl']


def chunk(smis):
    pl = _pl()
    v = pl.many(smis)
    return v, pl.n_exact, pl.n_key


def main(which):
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    d = S2 / f'tables_{which}'
    m = pd.read_parquet(d / 'pool/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    smis = m.smiles.astype(str).tolist()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    C = 2000
    tasks = [smis[i:i + C] for i in range(0, len(smis), C)]
    vals, nex, nkey = [], 0, 0
    with get_context('fork').Pool(nw) as P:
        for k, (v, a, b) in enumerate(P.imap(chunk, tasks, chunksize=1)):
            vals.append(v)
            if k % 50 == 0:
                log(f'chunk {k+1}/{len(tasks)}')
    # n_exact・n_key は worker ごとの累計なので記録しない (引けた割合だけ)
    pop = np.concatenate(vals)
    assert len(pop) == len(m)
    found = np.isfinite(pop)
    assert found.mean() > 0.5, f'引けた割合 {found.mean():.3f} が低すぎる (配線を疑う)'
    lsid = np.nan_to_num(pop, nan=0.0).astype(np.float16)
    out = d / 'pop'; out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'pool_lsid.npy', lsid); np.save(out / 'pool_lpmid.npy', np.zeros(len(m), np.float16))
    inr = (m.mass.values >= 157) & (m.mass.values <= 1159)
    info = dict(which=which, n=len(m), found_frac=float(found.mean()), found_frac_mass_157_1159=float(found[inr].mean()),
                n_mass_157_1159=int(inr.sum()), pop_q={q: float(np.quantile(lsid[found].astype(np.float64), q)) for q in (0.1, 0.5, 0.9, 0.99)},
                secs=round(time.time() - T0))
    if which == 'v2':
        from scipy.stats import spearmanr
        ref = np.load(DMI / 'pool_lsid.npy').astype(np.float64) + np.load(DMI / 'pool_lpmid.npy').astype(np.float64)
        assert len(ref) == len(m)
        both = found & (ref > 0)
        dd = lsid.astype(np.float64)[both] - ref[both]
        info['vs_dmitrii'] = dict(ref_found_frac=float((ref > 0).mean()), ref_found_frac_mass_157_1159=float((ref[inr] > 0).mean()),
                                  found_agree=float(np.mean(found == (ref > 0))), mine_only=int((found & (ref <= 0)).sum()),
                                  ref_only=int((~found & (ref > 0)).sum()), ref_only_mass_157_1159=int((~found & (ref > 0) & inr).sum()),
                                  spearman_both=float(spearmanr(lsid.astype(np.float64)[both], ref[both]).correlation),
                                  absdiff_le_0p1=float(np.mean(np.abs(dd) <= 0.1)),
                                  diff_q={q: float(np.quantile(dd, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(EV / f'pop_{which}.json', 'w'), indent=1)
    log(info)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=['v1', 'v2'], required=True)
    main(ap.parse_args().which)
