"""Holdout-clean class-3 generation priors (track C, lever 5 item 4).

Tables (built by priors_build.py from random holdout-clean COCONUT parents; "found" = the single-transform
product exists in the pool after removing every non-train-fold key of work/split.parquet):
  * transform found-rate   p(tf)            -> gen_tf_logfr   = log p(tf)
  * (transform, site env)  p(tf, env_r)     -> gen_site_logfr = log p(site) with back-off env3 -> env2 -> env1 -> tf,
                                               a level is used only when its parent-product count n >= MIN_N (20),
                                               smoothed (s + A*p_coarser) / (n + A)
  * sibling rank: rank (1 = most frequent) of the product's gen_site_logfr among all distinct products the same
    transform (or 2-step combo) gives on the same parent; n_sib = number of such siblings.

Site environment = unfolded Morgan (radius r = 1..3, sparse count generator) identifier of the reaction-centre atom
(atom mapped ':1' in the template) of the PARENT; a missing radius falls back to the previous radius' id.

Usage
    from priors import Priors
    pr = Priors()                                    # loads work/analysis/class3_v2/prior_tables.pkl
    pr.features(parent_smiles, product_smiles, 'hexose_O')          # or ('hexose_O', 'methyl_O') / 'hexose_O+methyl_O'
    -> dict(gen_tf_logfr, gen_site_logfr, gen_sib_rank, gen_n_sib)   (None if the transform does not reproduce the product)
    pr.group(parent_smiles, combo) -> {standardized product smiles: features}   (cached; use for many products)

Products are matched on chem.standardize_smiles (what Engine.generate emits).
"""
from __future__ import annotations

import math
import os
import pickle
import sys
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_R = os.environ.get('P136_ROOT', 'C:/Users/omen/Desktop/envedaCasmi')  # P136: root from env
if f'{_R}/src' not in sys.path:
    sys.path.insert(0, f'{_R}/src')
from casmi import chem, derive  # noqa: E402

TABLES = f'{_R}/work/analysis/class3_v2/prior_tables.pkl'
MIN_N = 20
A = 2.0
MAX_PROD_TABLE = 200

_RX = {}
_GEN = {}


def _rdk():
    if 'Chem' not in _GEN:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, rdFingerprintGenerator
        RDLogger.DisableLog('rdApp.*')
        _GEN['Chem'] = Chem; _GEN['AllChem'] = AllChem
        _GEN['morgan'] = rdFingerprintGenerator.GetMorganGenerator(radius=3)
        _GEN['rfg'] = rdFingerprintGenerator
    return _GEN


def rxn(name):
    if name not in _RX:
        _RX[name] = _rdk()['AllChem'].ReactionFromSmarts(derive._TRANSFORMS[name][0])
    return _RX[name]


def atom_envs(mol) -> Dict[int, Tuple[int, int, int]]:
    """atom idx -> (env1, env2, env3) unfolded Morgan ids of the atom environment (fallback to smaller radius)."""
    g = _rdk()
    ao = g['rfg'].AdditionalOutput(); ao.AllocateBitInfoMap()
    g['morgan'].GetSparseCountFingerprint(mol, additionalOutput=ao)
    env = {}
    for bit, lst in ao.GetBitInfoMap().items():
        for a, r in lst:
            env[(a, r)] = int(bit)
    out = {}
    for a in range(mol.GetNumAtoms()):
        e0 = env.get((a, 0), -1)
        e1 = env.get((a, 1), e0)
        e2 = env.get((a, 2), e1)
        e3 = env.get((a, 3), e2)
        out[a] = (e1, e2, e3)
    return out


def _dheavy(name):
    return sum(v for e, v in derive._TRANSFORMS[name][1].items() if e != 'H')


def enumerate_products(mol, name, max_products=MAX_PROD_TABLE) -> List[Tuple[object, str, int]]:
    """Distinct products of one transform: list of (product mol, canonical smiles, site atom idx in `mol`).
    Products whose heavy-atom count is not parent + transform delta are dropped: removal templates such as
    '[O:1]CC>>[O:1]' cut rings/chains and return a fragment (e.g. acetic acid), which the engine's mass filter
    would reject anyway but which would inflate found-rates ('found' fragments are trivially in the pool)."""
    Chem = _rdk()['Chem']
    try:
        prods = rxn(name).RunReactants((mol,))
    except Exception:
        return []
    want = mol.GetNumHeavyAtoms() + _dheavy(name)
    seen = {}
    out = []
    for p in prods:
        m = p[0]
        if m.GetNumAtoms() != want:          # reaction products carry no explicit H atoms
            continue
        site = -1
        for at in m.GetAtoms():
            if at.HasProp('old_mapno') and at.GetIntProp('old_mapno') == 1:
                site = at.GetIntProp('react_atom_idx'); break
        try:
            Chem.SanitizeMol(m); s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s in seen:
            continue
        seen[s] = 1
        out.append((m, s, site))
        if len(out) >= max_products:
            break
    return out


def _combo(transform) -> Tuple[str, ...]:
    if isinstance(transform, str):
        return tuple(transform.split('+'))
    return tuple(transform)


class Priors:
    def __init__(self, path: str = TABLES):
        with open(path, 'rb') as f:
            T = pickle.load(f)
        self.glob = T['glob']                     # global found rate
        self.tf = T['tf']                         # tf -> (sum, n)
        self.env = T['env']                       # r -> {(tf, env_r): (sum, n)}
        self.meta = T.get('meta', {})
        self.p_tf = {k: (s + A * self.glob) / (n + A) for k, (s, n) in self.tf.items()}
        self._cache = {}

    # --------------------------------------------------------------- per-step probabilities
    def p_transform(self, name: str) -> float:
        return self.p_tf.get(name, self.glob)

    def p_site(self, name: str, envs: Tuple[int, int, int]) -> float:
        p = self.p_transform(name)
        for r in (1, 2, 3):
            s_n = self.env[r].get((name, envs[r - 1]))
            if s_n is None:
                break
            s, n = s_n
            if n < MIN_N:
                break                                     # back off: coarser estimate kept
            p = (s + A * p) / (n + A)
        return p

    # --------------------------------------------------------------- group features
    def group(self, parent_smiles: str, transform, max_first=32, max_second=16, max_mols=24) -> Dict[str, dict]:
        """All products of `transform` (1 or 2 steps, derive.derive's enumeration limits) on the parent, keyed by
        standardized SMILES, with prior features."""
        combo = _combo(transform)
        ck = (parent_smiles, combo)
        if ck in self._cache:
            return self._cache[ck]
        Chem = _rdk()['Chem']
        mol = Chem.MolFromSmiles(parent_smiles)
        res: Dict[str, dict] = {}
        if mol is None:
            self._cache[ck] = res
            return res
        # frontier: list of (mol, sum log p_site, sum log p_tf)
        front = [(mol, 0.0, 0.0)]
        for depth, name in enumerate(combo):
            nxt = []
            lt = math.log(self.p_transform(name))
            for m, ls, ltf in front[:max_mols]:
                envs = atom_envs(m)
                for pm, s, site in enumerate_products(m, name, max_first if depth == 0 else max_second):
                    e = envs.get(site, (-1, -1, -1))
                    nxt.append((pm, ls + math.log(self.p_site(name, e)), ltf + lt))
            front = nxt
            if not front:
                break
        for pm, ls, ltf in front:
            try:
                s = Chem.MolToSmiles(pm)
            except Exception:
                continue
            std = chem.standardize_smiles(s)
            if std is None:
                continue
            if std not in res or ls > res[std]['gen_site_logfr']:
                res[std] = dict(gen_tf_logfr=ltf, gen_site_logfr=ls)
        if res:
            vals = np.array([v['gen_site_logfr'] for v in res.values()])
            for v in res.values():
                v['gen_sib_rank'] = int(1 + (vals > v['gen_site_logfr'] + 1e-12).sum())
                v['gen_n_sib'] = len(vals)
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[ck] = res
        return res

    def features(self, parent_smiles: str, product_smiles: str, transform) -> Optional[dict]:
        """Prior features of one generated product (None if the transform does not reproduce it)."""
        std = chem.standardize_smiles(product_smiles) or product_smiles
        return self.group(parent_smiles, transform).get(std)


FEATURE_NAMES = ['gen_tf_logfr', 'gen_site_logfr', 'gen_sib_rank', 'gen_n_sib']
