"""PubChem tier: mass-window lookup over ~80M structures with on-the-fly fingerprints.

Two-pass scoring per query: (1) cheap ECFP4 bits -> partial f.z on the ECFP4 subset of the model's
bits, keep top-N1; (2) full selected-bit fingerprints for those, full f.z, keep top-K.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import chem


class PubChemStore:
    def __init__(self, path='work/pubchem', verbose=True):
        t0 = time.time()
        self.mass = np.load(f'{path}/pc_mass.npy', mmap_mode='r')
        self.off = np.load(f'{path}/pc_off.npy', mmap_mode='r')
        self.buf = np.load(f'{path}/pc_smiles.npy', mmap_mode='r')
        self.n = len(self.mass)
        if verbose:
            print(f'[PubChem] {self.n:,} structures ({time.time()-t0:.1f}s)', flush=True)

    def window(self, target: float, ppm: float) -> np.ndarray:
        tol = target * ppm * 1e-6
        a = np.searchsorted(self.mass, target - tol, 'left'); b = np.searchsorted(self.mass, target + tol, 'right')
        return np.arange(a, b)

    def smiles(self, idx: np.ndarray) -> List[str]:
        out = []
        for i in idx:
            s, e = int(self.off[i]), int(self.off[i + 1])
            out.append(bytes(self.buf[s:e]).decode('ascii'))
        return out


_G: Dict[str, object] = {}


def _gens():
    if not _G:
        r = chem._rdkit()
        _G['ecfp4'] = r['gen'].GetMorganGenerator(radius=2, fpSize=4096)
    return _G


def ecfp4_bits(smiles: str) -> Optional[np.ndarray]:
    """uint8 (4096,) ECFP4 bits, or None. The molecule object is cached for the second pass."""
    r = chem._rdkit()
    m = r['Chem'].MolFromSmiles(smiles)
    if m is None:
        return None
    return _gens()['ecfp4'].GetFingerprintAsNumPy(m).astype(np.uint8)


def score_window(smiles_list: List[str], z: np.ndarray, bits: np.ndarray, n1: int = 300, k: int = 40,
                 exclude_fp: Optional[np.ndarray] = None, max_window: int = 20000, rng=None):
    """Return list of dicts (smiles, fp(selected bits float32), mass, formula, n_heavy, fz, pc_rank) for the
    top-k PubChem candidates by the model score z (selected-bit logits). bits: selected raw-bit indices.
    exclude_fp: (m, nbits) float32 fingerprints of base-pool candidates (duplicates are dropped)."""
    if len(smiles_list) == 0:
        return [], 0
    if len(smiles_list) > max_window:
        rng = rng or np.random.default_rng(0)
        smiles_list = [smiles_list[i] for i in rng.choice(len(smiles_list), max_window, replace=False)]
    # pass 1: ECFP4 subset of the selected bits (raw layout: ecfp4 occupies raw bits [0, 4096))
    sel_e = np.where(bits < 4096)[0]                  # positions (in selected space) that are ECFP4 bits
    raw_e = bits[sel_e]                               # raw ECFP4 bit indices
    z_e = z[sel_e].astype(np.float32)
    n = len(smiles_list)
    E = np.zeros((n, len(raw_e)), np.float32)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smiles_list):
        b = ecfp4_bits(s)
        if b is None:
            continue
        E[i] = b[raw_e]; ok[i] = True
    sc1 = E @ z_e
    sc1[~ok] = -1e9
    n1 = min(n1, int(ok.sum()))
    if n1 == 0:
        return [], n
    top1 = np.argpartition(-sc1, n1 - 1)[:n1]
    # pass 2: full fingerprints
    cands = []
    seen = set()
    if exclude_fp is not None and len(exclude_fp):
        for row in np.packbits(exclude_fp.astype(np.uint8), axis=1):
            seen.add(row.tobytes())
    for i in top1:
        s = smiles_list[i]
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        f = fp[bits].astype(np.float32)
        h = np.packbits(f.astype(np.uint8)).tobytes()
        if h in seen:
            continue
        seen.add(h)
        p = chem.mol_props(s)
        if p is None:
            continue
        cands.append(dict(smiles=s, fp=f, mass=p[1], formula=p[0], n_heavy=p[2], fz=float(f @ z)))
    cands.sort(key=lambda d: -d['fz'])
    for r, d in enumerate(cands):
        d['pc_rank'] = r
    return cands[:k], n
