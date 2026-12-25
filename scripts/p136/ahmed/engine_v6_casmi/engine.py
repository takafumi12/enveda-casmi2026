"""Evidence engine v6: turns one molecule's spectra into a candidate list with ranking features.

Channels
  L  library search      (entropy similarity to visible reference spectra of the same structure)
  A  analog propagation  (mass-shifted similarity to relatives, propagated through Tanimoto)
  M  spectrum->FP model  (f.z Bayes score; per-spectrum and merged views; element head)
  F  fragmentation       (MetFrag-lite peak explanation)
  S  subformula          (formula-level peak explanation)
  G  generated derivatives of strong analogs (class-3 candidates)

v6 changes against src/casmi/engine.py (22 Sep), all motivated by work/analysis/final_plan (lever 4, gates G1-G7):
  1. every rank feature uses AVERAGE-tie ranks within the query (_rank_norm); group features that used argmax
     average over tied maxima; the frag runtime guard selects tie-inclusively. No feature depends on the row order
     of the candidate list (the pool is concat(train, COCONUT), so any order dependence is a provenance leak) -> G1/G2.
  2. merged-view adduct: deterministic tie-break by training frequency (ADDUCT_TRAIN_COUNT), not set/hash order -> G7.
  3. analog features (ap, a1, best_tan, top_tan, mean_tan, ap_np, best_tan_np, ap_sum, tan_zero_shift) of a generated
     candidate exclude its donor (parent) structure; the donor relation stays explicit in gen_parent_sim/gen_parent_tan.
  4. generation config as data: GEN_PRESETS ('off', 'moderate', 'heavy') on the same code; EngineCfg.from_preset().
     Generated candidates are de-duplicated by score key against the pool window and each other.
     Pool parents (heavy) are never filtered by the query's train sid (the deployed engine cannot know it).
  5. channel id per candidate, defined by VISIBILITY of library spectra and never by provenance:
       chan 0 = pool entry with >= 1 visible library spectrum, 1 = pool entry without visible spectra
       (COCONUT-only, or all spectra hidden in simulation), 2 = generated.  A real class-1 truth is always 0, a real
       class-2 truth always 1 -- in simulation and on the test alike (gate G6 checks it by un-linking the truth).
  6. no pcl / tier / PubChem / cross-encoder features (G6).
  7. query spectra are cleaned at entry exactly like build.py's cache (idempotent for cached spectra), so raw test
     spectra and simulated spectra take the same path; single-spectrum n_merged = max(1, ce_n) as in FPNet training.
  8. Engine.run(..., perm=...) reorders candidates before any feature is computed (gate G2), unlink_pid removes the
     train link of one pool entry (gate G6).
  9. mass_ppm / mass_ppm_rank use the FORMULA mass (identical for all isomers of a formula). The stored pool masses
     carry provenance-dependent float noise (train-only structures sit ~1.5e-8 Da below the formula mass, 99% of them
     below; COCONUT ~4e-9 below, 27% above), which made the average-tie mass rank order same-formula isomers by
     provenance (found by gate G1's data check on the smoke rows).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import chem, frag as fragmod, fpnet
from .library import Library, SearchCfg
from .pool import Pool
from . import spectra as spmod
from .spectra import clean_peaks, merge_spectra, prep_query

ENGINE_VERSION = 'v6.3'
NP_LIBS = np.array([2, 3, 4, 5, 6, 7, 10])   # riken gnps massbank mona spectraverse msdial masaryk
ELEMS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']

# cache cleaning (build.build_spec_cache): relative floor 0.1 %, top-512, drop peaks > precursor + 2 Da
CLEAN_FLOOR, CLEAN_TOPK, CLEAN_OVER = 0.001, 512, 2.0

# spectrum counts per adduct in train.parquet (2,539,608 spectra) -- merged-view adduct tie-break (G7 exactness)
ADDUCT_TRAIN_COUNT = {
    "[M+H]+": 1324585, "[M-H]-": 465688, "[2M+Na]+": 190033, "[M+Na]+": 178092, "[2M+H]+": 92041,
    "[M+CH2O2-H]-": 83188, "[2M-H]-": 56172, "[M+NH4]+": 53452, "[M+Cl]-": 27511, "[M-H2O+H]+": 21682,
    "[M+K]+": 18955, "[M]+": 8818, "[M+C2H4O2-H]-": 7436, "[M-2H2O+H]+": 3439, "[M+2H]2+": 1717,
    "[2M+Na-2H]-": 1431, "[2M+CH2O2-H]-": 665, "[M-H2O]+": 624, "[M-CH3]-": 619, "[M-2H]-": 454, "[M]-": 446,
    "[2M+NH4]+": 378, "[M-H2O-H]-": 285, "[M-H5O3]+": 230, "[2M+C2H4O2-H]-": 187, "[M+C2H4N]+": 158,
    "[M+3H]3+": 138, "[M+2Na-H]+": 110, "[2M+K]+": 109, "[M-H2]2-": 103, "[M+Ca]2+": 85, "[M+CH5O]+": 67,
    "[M-H2N]+": 61, "[M+HNa]2+": 44, "[M+Li]+": 6,
}

# generation presets: the ONLY difference between arms is this data (gate: matched generation volume)
GEN_PRESETS: Dict[str, dict] = {
    'off': dict(generate=False),
    # == sim2-era defaults (the v1/v3.1/S1 recipe)
    'moderate': dict(generate=True, gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150,
                     gen_pool=False),
    # == src/casmi 22-Sep defaults (v3.4 used ~72 generated per molecule)
    'heavy': dict(generate=True, gen_n_analog=16, gen_min_sim=0.2, gen_max_per_parent=80, gen_max_total=500,
                  gen_pool=True, gen_pool_parents=10, gen_pool_max=150),
}


@dataclass
class EngineCfg:
    ppm_win: float = 10.0
    ppm_fallback: float = 30.0
    search: SearchCfg = field(default_factory=SearchCfg)
    sim_power: float = 4.0
    n_analog: int = 100
    analog_query: str = 'merged'     # merged | each
    max_query_spectra: int = 16
    use_frag: bool = True
    use_subformula: bool = True
    frag_max_cand: int = 600         # runtime guard (by model score, tie-inclusive)
    clean_query: bool = True         # clean query spectra exactly like the library cache
    preset: str = 'off'
    generate: bool = False           # class-3 derivative generation
    gen_n_analog: int = 6            # analogs used as parents
    gen_min_sim: float = 0.3
    gen_max_per_parent: int = 60
    gen_max_total: int = 150
    gen_tol_da: float = 0.004
    gen_pool: bool = False           # model-guided parents from the pool
    gen_pool_parents: int = 10
    gen_pool_max: int = 150

    @classmethod
    def from_preset(cls, name: str, **over) -> 'EngineCfg':
        d = dict(GEN_PRESETS[name]); d.update(over)
        return cls(preset=name, **d)

    def to_dict(self) -> dict:
        return asdict(self)


def _avg_rank(x: np.ndarray) -> np.ndarray:
    """1-based ranks of x ascending; ties share the average rank (== scipy.stats.rankdata(x, 'average'))."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0)
    o = np.argsort(x, kind='mergesort')
    xs = x[o]
    b = np.r_[True, xs[1:] != xs[:-1]]
    bid = np.cumsum(b) - 1
    starts = np.flatnonzero(b); ends = np.r_[starts[1:], n]
    avg = (starts + ends - 1) / 2.0 + 1.0
    r = np.empty(n); r[o] = avg[bid]
    return r


def _rank_norm(x):
    """0 = best (largest x) .. 1 = worst, average ranks for ties (order-invariant; gate G1)."""
    n = len(x)
    return (_avg_rank(-np.asarray(x, np.float64)) - 1.0) / max(1, n - 1)


def _z(x):
    """z-score with order-invariant statistics (mean/std of the SORTED float64 values)."""
    xs = np.sort(np.asarray(x, np.float64))
    s = xs.std()
    return ((np.asarray(x, np.float64) - xs.mean()) / s).astype(np.float32) if s > 1e-9 else np.zeros(len(xs), np.float32)


def _tanimoto(cf, af):
    cf = cf.astype(np.float32); af = af.astype(np.float32)
    inter = cf @ af.T
    return inter / (cf.sum(1)[:, None] + af.sum(1)[None, :] - inter + 1e-9)


def merged_adduct(adducts: Sequence[str]) -> str:
    """Most frequent adduct of a polarity group; ties -> most frequent in training, then alphabetical."""
    cnt: Dict[str, int] = {}
    for a in adducts:
        cnt[a] = cnt.get(a, 0) + 1
    best = max(cnt.values())
    return min((a for a in cnt if cnt[a] == best), key=lambda a: (-ADDUCT_TRAIN_COUNT.get(a, 0), a))


FEATURES: List[str] = [
    'lib_max', 'lib_mean', 'lib_top3', 'lib_nspec', 'lib_cos', 'lib_max_rank', 'lib_gap', 'lib_grp_max', 'lib_hit', 'lib_same_adduct',
    'ap', 'a1', 'best_tan', 'top_tan', 'mean_tan', 'ap_rank', 'ap_gap', 'ap_grp_max', 'top_sim',
    'ap_np', 'best_tan_np', 'top_sim_np', 'ap_np_gap', 'ap_sum', 'n_analog_hi', 'tan_zero_shift',
    'fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap',
    'fz_single', 'fz_single_gap', 'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap',
    'el_c', 'el_n', 'el_o', 'el_sum', 'el_rank',
    'fr_int', 'fr_int_mean', 'fr_cnt', 'fr_top10', 'fr_strict', 'fr_rank', 'fr_gap', 'fr_z', 'fr_n',
    'sf_int', 'sf_cnt', 'sf_top10', 'sf_rank', 'sf_gap', 'formula_share', 'n_formula', 'formula_is_top',
    'mass_ppm', 'mass_ppm_rank', 'n_heavy', 'fp_bits', 'n_cand', 'n_query', 'n_pos', 'n_neg', 'target_mass',
    'q_npeaks', 'lib_x_fz', 'ap_x_fz', 'agree_lib', 'agree_ap', 'fr_x_fz',
    'is_gen', 'gen_parent_sim', 'gen_steps', 'gen_parent_tan', 'n_gen', 'gen_rank_fz',
    'chan', 'n_chan_vis', 'n_chan_novis',
]
N_FEAT = len(FEATURES)
COL = {n: i for i, n in enumerate(FEATURES)}
# rank features -> (base feature, sign): rank of sign*base, 0 = best (gate G1 data check)
RANK_FEATURES = {'lib_max_rank': ('lib_max', 1), 'ap_rank': ('ap', 1), 'fz_rank': ('fz', 1), 'el_rank': ('el_sum', -1),
                 'fr_rank': ('fr_int', 1), 'sf_rank': ('sf_int', 1), 'mass_ppm_rank': ('mass_ppm', 'negabs')}
# never allowed (provenance / PubChem-tier priors; gate G6)
BANNED_FEATURES = ('tier', 'in_pcl', 'pcl_pubmed', 'pcl_patent', 'pcl_anno', 'pcl_rank', 'pcl_grp_max',
                   'grp_tier1_share', 'pc_rank', 'pc_n_window', 'pc_fz_gap', 'pc_n_cand', 'density_ratio', 'g_ratio',
                   'src', 'is_train', 'is_coconut', 'train_sid')


@dataclass
class Cands:
    """Candidate set = pool entries (pid >= 0) plus generated structures (pid = -1)."""
    pid: np.ndarray
    key: List[str]
    smiles: List[str]
    formula: List[str]
    mass: np.ndarray
    n_heavy: np.ndarray
    train_sid: np.ndarray
    fp: np.ndarray                  # (n, nbits) float32
    frags: List[Optional[np.ndarray]]
    is_gen: np.ndarray
    gen_sim: np.ndarray
    gen_steps: np.ndarray
    gen_tan: np.ndarray
    parent_sid: np.ndarray          # train sid of the donor structure (generated only; -1 otherwise)
    chan: np.ndarray                # 0 visible pool, 1 invisible pool, 2 generated (filled by Engine.run)

    def take(self, idx) -> 'Cands':
        idx = np.asarray(idx, np.int64)
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = [v[i] for i in idx] if isinstance(v, list) else v[idx]
        return Cands(**kw)


class Engine:
    def __init__(self, L: Library, pool: Pool, train_fp: np.ndarray, cfg: EngineCfg,
                 bank: Optional[fpnet.ModelBank] = None, verbose=True):
        """train_fp: packed (n_train_structs, nbytes) uint8 fingerprints of the selected bits (for analogs)."""
        self.L = L; self.pool = pool; self.cfg = cfg; self.bank = bank
        self.train_fp = train_fp
        t0 = time.time()
        self.rep = self._reps()
        # per-structure spectrum index (visibility of library spectra -> channel id)
        o = np.argsort(L.sid, kind='mergesort')
        self._sid_spec = o
        cnt = np.bincount(L.sid[L.sid >= 0], minlength=len(L.struct_mass))
        self._sid_off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        self._sid_first = int(np.searchsorted(L.sid[o], 0, 'left'))   # skip sid < 0 spectra
        self._fmass: Dict[str, float] = {}
        if verbose:
            print(f'[Engine {ENGINE_VERSION}] preset {cfg.preset} generate {cfg.generate} reps {len(self.rep["idx"]):,} '
                  f'({time.time()-t0:.1f}s)', flush=True)

    def _reps(self):
        """One representative spectrum per (structure, polarity, library): most cleaned peaks."""
        L = self.L
        grp = (L.sid.astype(np.int64) * 2 + (L.mode > 0)) * 16 + L.lib.astype(np.int64)
        order = np.lexsort((-L.n_clean, grp))
        g = grp[order]
        first = np.ones(len(order), bool); first[1:] = g[1:] != g[:-1]
        rep = order[first]
        m = L.smass[rep]; o = np.argsort(m, kind='mergesort'); rep = rep[o]
        return dict(idx=rep, sid=L.sid[rep], mass=m[o], mode=L.mode[rep], lib=L.lib[rep],
                    is_np=np.isin(L.lib[rep], NP_LIBS))

    def feature_masses(self, C: 'Cands') -> np.ndarray:
        """Formula mass per candidate (same value for every isomer of a formula); falls back to the stored mass when the
        formula string does not describe the structure (|diff| > 1e-4 Da, e.g. multi-component SMILES)."""
        out = np.array(C.mass, np.float64)
        for i, f in enumerate(C.formula):
            fm = self._fmass.get(f)
            if fm is None:
                c = chem.parse_formula(f)
                fm = chem.formula_mass(c) if c else np.nan
                self._fmass[f] = fm
            if np.isfinite(fm) and abs(fm - out[i]) < 1e-4:
                out[i] = fm
        return out

    def spectra_of_sid(self, sid: int) -> np.ndarray:
        a, b = self._sid_off[sid], self._sid_off[sid + 1]
        return self._sid_spec[self._sid_first + a:self._sid_first + b]

    def visible(self, tsid: np.ndarray, exclude: Optional[np.ndarray]) -> np.ndarray:
        """True if the pool entry is a train structure with >= 1 library spectrum not hidden by `exclude`."""
        tsid = np.asarray(tsid, np.int64)
        has = tsid >= 0
        out = np.zeros(len(tsid), bool)
        for i in np.flatnonzero(has):
            idx = self.spectra_of_sid(int(tsid[i]))
            out[i] = len(idx) > 0 and (exclude is None or not bool(exclude[idx].all()))
        return out

    def clean_spectra(self, spectra: List[dict]) -> List[dict]:
        out = []
        for s in spectra:
            m, v = clean_peaks(np.asarray(s['mz'], np.float64), np.asarray(s['it'], np.float64), float(s['prec']),
                               CLEAN_FLOOR, CLEAN_TOPK, CLEAN_OVER)
            d = dict(s); d['mz'] = m; d['it'] = v
            out.append(d)
        return out

    def prepare(self, spectra: List[dict]) -> List[dict]:
        """The query spectra exactly as run() uses them (first max_query_spectra, cleaned)."""
        spectra = spectra[:self.cfg.max_query_spectra]
        return self.clean_spectra(spectra) if self.cfg.clean_query else spectra

    # ------------------------------------------------------------------------------------
    def analogs(self, spectra, target, exclude=None, exclude_sid=-1, exclude_lib=-1):
        """Top analogs: list of (sid, sim, shift, is_np) sorted by sim desc."""
        cfg = self.cfg; L = self.L
        if cfg.analog_query == 'merged':
            aq = []
            for md in (1, -1):
                grp = [(s['mz'], s['it']) for s in spectra if s['mode'] == md]
                if grp:
                    mm, ii = merge_spectra(grp); aq.append((mm, ii, md))
        else:
            aq = [(s['mz'], s['it'], s['mode']) for s in spectra]
        rep = self.rep
        lo = np.searchsorted(rep['mass'], target - cfg.search.analog_win, 'left')
        hi = np.searchsorted(rep['mass'], target + cfg.search.analog_win, 'right')
        ridx = rep['idx'][lo:hi]; rmass = rep['mass'][lo:hi]; rmode = rep['mode'][lo:hi]
        rsid = rep['sid'][lo:hi]; rlib = rep['lib'][lo:hi]; rnp = rep['is_np'][lo:hi]
        keep = np.ones(len(ridx), bool)
        if exclude_sid >= 0:
            if exclude_lib >= 0:
                keep &= ~((rsid == exclude_sid) & (rlib == exclude_lib))
            else:
                keep &= rsid != exclude_sid
        if exclude is not None:
            keep &= ~exclude[ridx]
        ridx, rmass, rmode, rsid, rnp = ridx[keep], rmass[keep], rmode[keep], rsid[keep], rnp[keep]
        best: Dict[int, Tuple[float, float, bool]] = {}
        for mz, it, md in aq:
            qm, qp = L.prep(mz, it, cfg.search)
            if len(qm) == 0:
                continue
            sel = rmode == md
            if not sel.any():
                continue
            cidx = ridx[sel]; shift = (target - rmass[sel]).astype(np.float64)
            sc = spmod.search_shift(qm, qp, cidx, shift, L.off, L.mz, L.it, cfg.search.tol, cfg.search.ppm_tol,
                                    cfg.search.floor, cfg.search.topk, cfg.search.power, cfg.search.ent_weight)
            csid = rsid[sel]; cnp = rnp[sel]
            ntop = min(4 * cfg.n_analog, len(sc))
            topj = np.argpartition(-sc, ntop - 1)[:ntop] if ntop < len(sc) else np.arange(len(sc))
            for j in np.sort(topj):
                s = int(csid[j]); v = float(sc[j])
                if v > best.get(s, (-1.0, 0.0, False))[0]:
                    best[s] = (v, float(shift[j]), bool(cnp[j]))
        # sim desc, ties by sid (deterministic, independent of dict insertion order)
        items = sorted(best.items(), key=lambda x: (-x[1][0], x[0]))[:cfg.n_analog]
        return [(s, v[0], v[1], v[2]) for s, v in items]

    # ------------------------------------------------------------------------------------ generation
    def _accept(self, prods, target, tol, pfp, bits, seen_smi, seen_key, meta, out, max_total) -> bool:
        """Standardise, mass-filter and key-deduplicate products; returns True when max_total is reached."""
        for s in prods:
            std = chem.standardize_smiles(s)
            if std is None or std in seen_smi:
                continue
            seen_smi.add(std)
            p = chem.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                continue
            k = chem.score_key(std)
            if k is None or k in seen_key:
                continue
            fp = chem.raw_fingerprint(std)
            if fp is None:
                continue
            fp = fp[bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen_key.add(k)
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp, frags=None, tan=tan, **meta))
            if len(out) >= max_total:
                return True
        return False

    def generate(self, analogs, target, seen_smi: set, seen_key: set) -> List[dict]:
        """Derivatives of the strongest analogs whose mass matches the target."""
        from . import derive
        cfg = self.cfg; L = self.L
        out: List[dict] = []
        parents = [a for a in analogs if a[1] >= cfg.gen_min_sim][:cfg.gen_n_analog]
        tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
        for sid, sim, shift, _ in parents:
            pfp = np.unpackbits(np.asarray(self.train_fp[sid]))[:self.pool.nbits].astype(np.float32)
            delta = target - float(L.struct_mass[sid])
            try:
                prods = derive.derive(L.struct_smiles[sid], delta, tol=tol, max_steps=2, max_per_analog=cfg.gen_max_per_parent)
            except Exception:
                prods = []
            if self._accept(prods, target, tol, pfp, self.pool.bits, seen_smi, seen_key,
                            dict(sim=sim, steps=1, parent_sid=int(sid)), out, cfg.gen_max_total):
                break
        return out

    def pool_parents(self, target, z_avg, n_parents=10, drop_pid=-1):
        """Model-guided parents for class-3 generation: pool structures whose mass differs from the target by a
        known transformation delta, ranked by f.z (ties by pid). Never filtered by the query's train sid: the
        deployed engine cannot know it (a class-1/2 truth in the pool can be a parent there, too)."""
        from . import derive
        P = self.pool
        if derive._COMBOS is None:
            derive.matching_transforms(0.0)
        deltas = np.array(sorted(set(round(m, 4) for _, m in derive._COMBOS)))
        tol = max(self.cfg.gen_tol_da, target * self.cfg.ppm_win * 1e-6)
        lo = np.searchsorted(P.mass, target - deltas - tol, 'left'); hi = np.searchsorted(P.mass, target - deltas + tol, 'right')
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a]) if len(lo) else np.zeros(0, np.int64)
        idx = np.unique(idx)
        if drop_pid >= 0:
            idx = idx[idx != drop_pid]
        if len(idx) == 0:
            return []
        if len(idx) > 15000:
            idx = idx[np.lexsort((idx, np.abs(P.mass[idx] - target)))[:15000]]
        fz = P.fps(idx).astype(np.float32) @ z_avg
        o = np.lexsort((idx, -fz))[:n_parents]
        return [(int(idx[j]), float(fz[j])) for j in o]

    def generate_from_parents(self, parents, target, seen_smi: set, seen_key: set, max_total: int) -> List[dict]:
        """Derivatives of pool structures (parents: list of (pid, score))."""
        from . import derive
        cfg = self.cfg; P = self.pool
        out: List[dict] = []
        tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
        for pid, sc in parents:
            pfp = P.fps([pid])[0].astype(np.float32)
            delta = target - float(P.mass[pid])
            try:
                prods = derive.derive(P.smiles[pid], delta, tol=tol, max_steps=2, max_per_analog=cfg.gen_max_per_parent)
            except Exception:
                prods = []
            if self._accept(prods, target, tol, pfp, P.bits, seen_smi, seen_key,
                            dict(sim=0.0, steps=2, parent_sid=int(P.train_sid[pid])), out, max_total):
                break
        return out

    # ------------------------------------------------------------------------------------ candidates
    def candidates(self, target, drop_pid=-1, generated: Optional[List[dict]] = None, unlink_pid=-1) -> Cands:
        P = self.pool
        cand = self.window(target, drop_pid)
        n = len(cand); g = list(generated or [])
        tsid = P.train_sid[cand].astype(np.int64).copy()
        if unlink_pid >= 0:
            tsid[cand == unlink_pid] = -1
        fp = (np.concatenate([P.fps(cand).astype(np.float32).reshape(n, P.nbits)] + [x['fp'][None] for x in g])
              if (n + len(g)) else np.zeros((0, P.nbits), np.float32))
        return Cands(
            pid=np.concatenate([cand, np.full(len(g), -1)]).astype(np.int64),
            key=[P.key[c] for c in cand] + [x['key'] for x in g],
            smiles=[P.smiles[c] for c in cand] + [x['smiles'] for x in g],
            formula=[P.formula[c] for c in cand] + [x['formula'] for x in g],
            mass=np.concatenate([P.mass[cand], [x['mass'] for x in g]]).astype(np.float64),
            n_heavy=np.concatenate([P.n_heavy[cand], [x['n_heavy'] for x in g]]).astype(np.int32),
            train_sid=np.concatenate([tsid, np.full(len(g), -1)]).astype(np.int64),
            fp=fp,
            frags=[None] * (n + len(g)),
            is_gen=np.concatenate([np.zeros(n), np.ones(len(g))]).astype(np.float32),
            gen_sim=np.concatenate([np.zeros(n), [x['sim'] for x in g]]).astype(np.float32),
            gen_steps=np.concatenate([np.zeros(n), [x['steps'] for x in g]]).astype(np.float32),
            gen_tan=np.concatenate([np.zeros(n), [x['tan'] for x in g]]).astype(np.float32),
            parent_sid=np.concatenate([np.full(n, -1), [x['parent_sid'] for x in g]]).astype(np.int64),
            chan=np.concatenate([np.zeros(n), np.full(len(g), 2)]).astype(np.int8),
        )

    def window(self, target, drop_pid=-1) -> np.ndarray:
        P = self.pool
        cand = P.window(target, self.cfg.ppm_win)
        if len(cand) == 0:
            cand = P.window(target, self.cfg.ppm_fallback)
        if drop_pid >= 0:
            cand = cand[cand != drop_pid]
        return cand

    def model_logits(self, spectra):
        """(z_single, z_merged, el_pred, items_s, items_m) from the FP model bank, or None."""
        if self.bank is None:
            return None
        items_s = []
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
            ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
            items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']),
                                ce=float(s['ce']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                                n_merged=min(max(1, int(s.get('ce_n', 1))), 8), mode=float(s['mode'])))
        items_m = []
        for md in (1, -1):
            grp = [s for s in spectra if s['mode'] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
            ad = merged_adduct([s['adduct'] for s in grp])
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                                n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
        zs, els = self.bank.logits_el(items_s)
        zm, elm = self.bank.logits_el(items_m)
        return zs.mean(0), zm.mean(0), 0.5 * (els.mean(0) + elm.mean(0)), items_s, items_m

    # ------------------------------------------------------------------------------------
    def run(self, spectra: List[dict], target: float, exclude: Optional[np.ndarray] = None,
            exclude_sid: int = -1, exclude_lib: int = -1, drop_pid: int = -1, unlink_pid: int = -1,
            perm: Optional[Callable[['Cands'], np.ndarray]] = None, logits=None):
        """spectra: list of dict(mz, it, mode(+1/-1), adduct(str), prec, ce, ce_n).
        exclude: boolean mask over library spectra to hide (simulation); exclude_sid/exclude_lib: representatives to
        hide for the analog channel; drop_pid: remove this pool entry (class-3 sim); unlink_pid: treat this pool entry
        as COCONUT-only (gate G6); perm: callable(Cands) -> permutation applied before features (gate G2);
        logits: precomputed model_logits output (gates re-use it to isolate the non-model code).
        Returns (Cands, X, info)."""
        cfg = self.cfg; L = self.L; P = self.pool
        spectra = self.prepare(spectra)
        queries = [(s['mz'], s['it'], s['mode']) for s in spectra]
        analogs = self.analogs(spectra, target, exclude, exclude_sid, exclude_lib)
        ml = logits if logits is not None else self.model_logits(spectra)
        gen = []
        if cfg.generate:
            win = self.window(target, drop_pid)
            seen_smi = set(P.smiles[c] for c in win); seen_key = set(P.key[c] for c in win)
            if analogs:
                gen = self.generate(analogs, target, seen_smi, seen_key)
            if cfg.gen_pool and ml is not None:
                parents = self.pool_parents(target, 0.5 * (ml[0] + ml[1]), cfg.gen_pool_parents, drop_pid)
                gen = gen + self.generate_from_parents(parents, target, seen_smi, seen_key, cfg.gen_pool_max)
        C = self.candidates(target, drop_pid, gen, unlink_pid)
        vis = self.visible(C.train_sid, exclude)
        C.chan = np.where(C.is_gen > 0, 2, np.where(vis, 0, 1)).astype(np.int8)
        if perm is not None:
            C = C.take(perm(C))
        nc = len(C.pid)
        if nc == 0:
            return C, np.zeros((0, N_FEAT), np.float32), dict(n_cand=0, lib_max=0.0, top_sim=0.0, fzmax=0.0, n_gen=0,
                                                               n_vis=0, n_novis=0, n_analog=len(analogs))
        cfp = C.fp; cbits = cfp.sum(1)
        n_pos = sum(1 for s in spectra if s['mode'] > 0); n_neg = len(spectra) - n_pos
        X = np.zeros((nc, N_FEAT), np.float32)
        col = COL

        # ---------------- L: library search (per query spectrum, same polarity) --------------
        lib_max = np.zeros(nc); lib_mean = np.zeros(nc); lib_top3 = np.zeros(nc); lib_n = np.zeros(nc)
        lib_cos = np.zeros(nc); lib_same_ad = np.zeros(nc)
        sid2c: Dict[int, int] = {int(s): i for i, s in enumerate(C.train_sid) if s >= 0}
        per_spec_max: Dict[int, List[float]] = {}
        for qi, (mz, it, mode) in enumerate(queries):
            qm, qp = L.prep(mz, it, cfg.search)
            if len(qm) == 0:
                continue
            lc = L.window(target, cfg.search.ppm_win, exclude, mode)
            if len(lc) == 0:
                continue
            sc = spmod.search(qm, qp, lc, L.off, L.mz, L.it, cfg.search.tol, cfg.search.ppm_tol,
                              cfg.search.floor, cfg.search.topk, cfg.search.power, cfg.search.ent_weight, 0)
            scc = spmod.search(qm, qp, lc, L.off, L.mz, L.it, cfg.search.tol, cfg.search.ppm_tol,
                               cfg.search.floor, cfg.search.topk, cfg.search.power, cfg.search.ent_weight, 1)
            q_ad = chem.adduct_index(spectra[qi]['adduct'])
            best_this: Dict[int, float] = {}
            for j, s in enumerate(lc):
                ci = sid2c.get(int(L.sid[s]))
                if ci is None:
                    continue
                v = float(sc[j])
                if v > best_this.get(ci, 0.0):
                    best_this[ci] = v
                if v > lib_max[ci]:
                    lib_max[ci] = v
                if float(scc[j]) > lib_cos[ci]:
                    lib_cos[ci] = float(scc[j])
                if L.adduct_ix[s] == q_ad and v > lib_same_ad[ci]:
                    lib_same_ad[ci] = v
                lib_n[ci] += 1
            for ci, v in best_this.items():
                per_spec_max.setdefault(ci, []).append(v)
        nq = max(1, len(queries))
        for ci, vs in per_spec_max.items():
            lib_mean[ci] = sum(vs) / nq
            lib_top3[ci] = float(np.mean(sorted(vs)[-3:]))
        lib_n = lib_n / nq
        lmax = float(lib_max.max())
        X[:, col['lib_max']] = lib_max; X[:, col['lib_mean']] = lib_mean; X[:, col['lib_top3']] = lib_top3
        X[:, col['lib_nspec']] = np.log1p(lib_n); X[:, col['lib_cos']] = lib_cos
        X[:, col['lib_max_rank']] = _rank_norm(lib_max); X[:, col['lib_gap']] = lib_max - lmax
        X[:, col['lib_grp_max']] = lmax; X[:, col['lib_hit']] = (lib_max > 0).astype(np.float32)
        X[:, col['lib_same_adduct']] = lib_same_ad

        # ---------------- A: analog propagation (donor-free for generated candidates) --------
        ap = a1 = best_tan = top_tan = mean_tan = ap_sum = tan0 = np.zeros(nc, np.float32)
        ap_np = best_tan_np = np.zeros(nc, np.float32)
        top_sim = top_sim_np = 0.0; n_hi = 0
        if analogs:
            aid = np.array([a[0] for a in analogs]); asim = np.array([a[1] for a in analogs], np.float32)
            ashift = np.array([a[2] for a in analogs]); anp = np.array([a[3] for a in analogs])
            afp = np.unpackbits(np.asarray(self.train_fp[aid]), axis=1)[:, :P.nbits]
            tan = _tanimoto(cfp, afp)
            use = np.ones(tan.shape, bool)                       # False = donor column of a generated candidate
            gi = np.flatnonzero(C.parent_sid >= 0)
            if len(gi):
                col_of = {int(s): j for j, s in enumerate(aid)}
                for i in gi:
                    j = col_of.get(int(C.parent_sid[i]))
                    if j is not None:
                        use[i, j] = False
            tu = np.where(use, tan, 0.0).astype(np.float32)
            w4 = asim ** cfg.sim_power
            ap = (tu * w4[None, :]).max(1); a1 = (tu * asim[None, :]).max(1)
            best_tan = tu.max(1)
            first_ok = np.argmax(use, axis=1)                    # first (top-ranked) non-donor analog
            top_tan = np.where(use.any(1), tan[np.arange(nc), first_ok], 0.0).astype(np.float32)
            top_sim = float(asim[0])
            wsum = (use * w4[None, :]).sum(1)
            mean_tan = ((tu * w4[None, :]).sum(1) / (wsum + 1e-9)).astype(np.float32)
            ap_sum = np.log1p((tu * w4[None, :]).sum(1))
            n_hi = int((asim > 0.5).sum())
            z0 = np.abs(ashift) < 0.01
            tan0 = (tu[:, z0] * asim[None, z0]).max(1) if z0.any() else np.zeros(nc, np.float32)
            if anp.any():
                ap_np = (tu[:, anp] * w4[None, anp]).max(1); best_tan_np = tu[:, anp].max(1)
                top_sim_np = float(asim[anp][0])
        apmax = float(ap.max())
        X[:, col['ap']] = ap; X[:, col['a1']] = a1; X[:, col['best_tan']] = best_tan; X[:, col['top_tan']] = top_tan
        X[:, col['mean_tan']] = mean_tan; X[:, col['ap_rank']] = _rank_norm(ap); X[:, col['ap_gap']] = ap - apmax
        X[:, col['ap_grp_max']] = apmax; X[:, col['top_sim']] = top_sim
        X[:, col['ap_np']] = ap_np; X[:, col['best_tan_np']] = best_tan_np; X[:, col['top_sim_np']] = top_sim_np
        X[:, col['ap_np_gap']] = ap_np - float(ap_np.max())
        X[:, col['ap_sum']] = ap_sum; X[:, col['n_analog_hi']] = n_hi; X[:, col['tan_zero_shift']] = tan0

        # ---------------- M: spectrum -> fingerprint model ----------------------------------
        # products in float64, then rounded to float32: identical fingerprints get identical scores wherever they sit
        # in the candidate list (float32 BLAS reductions are position-dependent at ~1e-6; gate G2)
        fz_avg = np.zeros(nc, np.float32); fz_s = np.zeros(nc, np.float32); fz_m = np.zeros(nc, np.float32)
        el_pred = None
        if ml is not None:
            z_single, z_merged, el_pred, items_s, items_m = ml
            c64 = cfp.astype(np.float64)
            zs64 = np.asarray(z_single, np.float64); zm64 = np.asarray(z_merged, np.float64)
            fz_s = (c64 @ zs64).astype(np.float32); fz_m = (c64 @ zm64).astype(np.float32)
            z_avg = 0.5 * (zs64 + zm64)
            fz_avg = (c64 @ z_avg).astype(np.float32)
            pz = 1.0 / (1.0 + np.exp(-np.clip(z_avg, -30, 30))); pz = np.clip(pz, 1e-6, 1 - 1e-6)
            lp, lq = np.log(pz), np.log(1 - pz)
            ll = (c64 @ (lp - lq) + math.fsum(lq)).astype(np.float32)
            X[:, col['fp_ll']] = ll / max(1.0, P.nbits) * 100
            X[:, col['fp_ll_gap']] = (ll - ll.max()) / 100.0
            X[:, col['fp_cos']] = ((c64 @ pz) / (np.sqrt(cbits) * np.linalg.norm(pz) + 1e-9)).astype(np.float32)
            pb = (pz > 0.5).astype(np.float32)
            inter = cfp @ pb
            X[:, col['fp_tan']] = inter / (cbits + pb.sum() - inter + 1e-9)
        fzmax = float(fz_avg.max())
        sm = np.exp((fz_avg.astype(np.float64) - fzmax) / math.sqrt(P.nbits) * 4.0); sm = sm / math.fsum(sm)
        mr = _rank_norm(fz_avg)
        X[:, col['fz']] = fz_avg / 100.0; X[:, col['fz_z']] = _z(fz_avg); X[:, col['fz_rank']] = _rank_norm(fz_avg)
        X[:, col['fz_gap']] = (fz_avg - fzmax) / 100.0; X[:, col['fz_norm']] = fz_avg / np.sqrt(np.maximum(cbits, 1)) / 10.0
        X[:, col['fz_top']] = (fz_avg == fzmax).astype(np.float32); X[:, col['fz_softmax']] = sm
        X[:, col['fz_grp_ent']] = -math.fsum(sm * np.log(sm + 1e-12))
        srt = np.sort(fz_avg)[::-1]
        X[:, col['fz_grp_gap']] = (srt[0] - srt[1]) / 100.0 if nc > 1 else 0.0
        X[:, col['fz_single']] = fz_s / 100.0; X[:, col['fz_single_gap']] = (fz_s - fz_s.max()) / 100.0
        X[:, col['fz_merged']] = fz_m / 100.0; X[:, col['fz_merged_gap']] = (fz_m - fz_m.max()) / 100.0
        if el_pred is not None:
            E = np.zeros((nc, len(ELEMS)), np.float32)
            for i in range(nc):
                fv = fragmod.formula_vec(C.formula[i])
                if fv is not None:
                    E[i] = np.log1p(fv)
            d = np.abs(E - el_pred[None, :])
            X[:, col['el_c']] = d[:, 0]; X[:, col['el_n']] = d[:, 2]; X[:, col['el_o']] = d[:, 3]
            X[:, col['el_sum']] = d.sum(1); X[:, col['el_rank']] = _rank_norm(-d.sum(1))

        # ---------------- F: fragmentation ---------------------------------------------------
        peaks = []
        for s in spectra:
            m, v = prep_query(np.asarray(s['mz'], np.float64), np.asarray(s['it'], np.float64), 0.002, 128, 1.0, False)
            if len(m):
                peaks.append((m, v / v.max(), s['adduct']))
        if cfg.use_frag and peaks:
            sel = np.arange(nc)
            if nc > cfg.frag_max_cand:
                thr = np.sort(fz_avg)[::-1][cfg.frag_max_cand - 1]
                sel = np.flatnonzero(fz_avg >= thr)             # tie-inclusive (order-invariant)
            fr = np.zeros((nc, 5), np.float32); frn = np.zeros(nc, np.float32)
            for i in sel:
                if C.frags[i] is not None:
                    fg = C.frags[i]
                elif C.pid[i] >= 0:
                    fg = P.frags(int(C.pid[i]))
                else:
                    fg = fragmod.fragments_for_smiles(C.smiles[i]); C.frags[i] = fg
                fr[i] = fragmod.frag_features(fg, peaks); frn[i] = len(fg)
            X[:, col['fr_int']] = fr[:, 0]; X[:, col['fr_int_mean']] = fr[:, 1]; X[:, col['fr_cnt']] = fr[:, 2]
            X[:, col['fr_top10']] = fr[:, 3]; X[:, col['fr_strict']] = fr[:, 4]
            X[:, col['fr_rank']] = _rank_norm(fr[:, 0]); X[:, col['fr_gap']] = fr[:, 0] - fr[:, 0].max()
            X[:, col['fr_z']] = _z(fr[:, 0]); X[:, col['fr_n']] = np.log1p(frn)
        # ---------------- S: subformula ------------------------------------------------------
        uniq: Dict[str, int] = {}
        for f in C.formula:
            uniq[f] = uniq.get(f, 0) + 1
        X[:, col['n_formula']] = len(uniq)
        X[:, col['formula_share']] = np.array([uniq[f] / nc for f in C.formula], np.float32)
        if cfg.use_subformula and peaks:
            sf_cache = {f: fragmod.subformula_features(fragmod.formula_vec(f), peaks) for f in sorted(uniq)}
            sf = np.stack([sf_cache[f] for f in C.formula])
            X[:, col['sf_int']] = sf[:, 0]; X[:, col['sf_cnt']] = sf[:, 2]; X[:, col['sf_top10']] = sf[:, 3]
            X[:, col['sf_rank']] = _rank_norm(sf[:, 0]); X[:, col['sf_gap']] = sf[:, 0] - sf[:, 0].max()
            X[:, col['formula_is_top']] = (sf[:, 0] >= sf[:, 0].max() - 1e-6).astype(np.float32)
        # ---------------- priors / group ------------------------------------------------------
        ppm = (self.feature_masses(C) - target) / target * 1e6
        X[:, col['mass_ppm']] = ppm; X[:, col['mass_ppm_rank']] = _rank_norm(-np.abs(ppm))
        X[:, col['n_heavy']] = C.n_heavy; X[:, col['fp_bits']] = cbits / 100.0
        X[:, col['n_cand']] = math.log(nc); X[:, col['n_query']] = len(spectra); X[:, col['n_pos']] = n_pos; X[:, col['n_neg']] = n_neg
        X[:, col['target_mass']] = target / 1000.0
        X[:, col['q_npeaks']] = math.log1p(float(np.mean([len(s['mz']) for s in spectra]))) if spectra else 0.0
        X[:, col['lib_x_fz']] = lib_max * (1.0 - mr); X[:, col['ap_x_fz']] = ap * (1.0 - mr)
        if lmax > 0:
            tb = lib_max == lmax
            X[:, col['agree_lib']] = math.fsum(1.0 - mr[tb]) / int(tb.sum())
        if apmax > 0:
            tb = ap == apmax
            X[:, col['agree_ap']] = math.fsum(1.0 - mr[tb]) / int(tb.sum())
        X[:, col['fr_x_fz']] = X[:, col['fr_int']] * (1.0 - mr)
        # ---------------- G: generated candidates --------------------------------------------
        X[:, col['is_gen']] = C.is_gen; X[:, col['gen_parent_sim']] = C.gen_sim; X[:, col['gen_steps']] = C.gen_steps
        X[:, col['gen_parent_tan']] = C.gen_tan; X[:, col['n_gen']] = float(C.is_gen.sum())
        if C.is_gen.any():
            gi = np.where(C.is_gen > 0)[0]
            X[gi, col['gen_rank_fz']] = _rank_norm(fz_avg[gi])
        # ---------------- channel (visibility, not provenance) --------------------------------
        n_vis = int((C.chan == 0).sum()); n_novis = int((C.chan == 1).sum())
        X[:, col['chan']] = C.chan; X[:, col['n_chan_vis']] = math.log1p(n_vis); X[:, col['n_chan_novis']] = math.log1p(n_novis)
        info = dict(n_cand=nc, lib_max=lmax, top_sim=top_sim, fzmax=fzmax, n_gen=int(C.is_gen.sum()),
                    n_vis=n_vis, n_novis=n_novis, n_analog=len(analogs))
        return C, X, info
