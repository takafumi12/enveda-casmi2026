"""One code path for simulation and Kaggle inference (gate G7).

  build_engine(...)            Library + Pool (+ memory-mapped arrays) + FP model bank + EngineCfg preset
  spectra_from_library(L, ix)  query spectra from the cleaned cache (simulation)
  spectra_from_rows(df)        query spectra from test.parquet-format rows (Kaggle); the engine cleans them at entry
  target_from_rows(df)         median neutral mass of the rows (Kaggle)
  predict_list(C, score)       submission list: final_order (score desc, provenance-neutral tie-break), key-dedup, top 25
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from . import chem, fpnet
from .engine import Engine, EngineCfg, ENGINE_VERSION
from .library import Library
from .pool import Pool
from .ranker import final_order


def build_engine(workdir: str = 'work', models: Sequence[str] = (), preset: str = 'moderate', device: str = 'cuda',
                 mmap: bool = True, verbose: bool = True, **over) -> Engine:
    L = Library(workdir, verbose=verbose, mmap=mmap, lean=True)
    P = Pool(workdir, verbose=verbose, mmap=mmap)
    tfp = np.load(f'{workdir}/train_fp_sel.npy', mmap_mode='r' if mmap else None)
    bank = fpnet.ModelBank(list(models), device=device) if models else None
    cfg = EngineCfg.from_preset(preset, **over)
    return Engine(L, P, tfp, cfg, bank, verbose=verbose)


def adduct_str(ix: int) -> str:
    return chem.ADDUCT_LIST[ix] if ix < len(chem.ADDUCT_LIST) else '<unk>'


def spectra_from_library(L: Library, qidx: Sequence[int]) -> List[dict]:
    ce = L.meta.ce_mean.values; cen = L.meta.ce_n.values
    return [dict(mz=L.mz[L.off[i]:L.off[i + 1]], it=L.it[L.off[i]:L.off[i + 1]], mode=int(L.mode[i]),
                 adduct=adduct_str(int(L.adduct_ix[i])), prec=float(L.prec[i]), ce=float(ce[i]), ce_n=int(cen[i]))
            for i in qidx]


def spectra_from_rows(df) -> List[dict]:
    """Rows with ms2_mzs, ms2_normalized_intensities, ionization_mode, adduct, precursor_mz, collision_energy_ev
    (test.parquet / train.parquet format). CE semantics match build.build_spec_cache (ce = mean or nan,
    ce_n = number of values, 0 if missing); the engine uses max(1, ce_n) like FPNet training."""
    out = []
    for r in df.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.zeros(0) if ce is None else np.atleast_1d(np.asarray(ce, dtype=np.float64))
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                        ce=float(ce_arr.mean()) if len(ce_arr) else float('nan'), ce_n=int(len(ce_arr))))
    return out


def target_from_rows(df) -> Optional[float]:
    nm = chem.neutral_mass(df.precursor_mz.values.astype(np.float64), df.adduct.values)
    nm = nm[np.isfinite(nm)]
    return float(np.median(nm)) if len(nm) else None


def predict_list(C, score: np.ndarray, k: int = 25) -> List[str]:
    out, seen = [], set()
    for i in final_order(score, C.key):
        kk = C.key[i]
        if kk in seen:
            continue
        seen.add(kk); out.append(C.smiles[i])
        if len(out) >= k:
            break
    return out
