"""F-ionize: ionization / adduct consistency between the query's adducts (+ polarities) and each candidate's chemistry.

Two parts, both order-invariant and provenance-free:
  1. a LEARNED ionization prior P(polarity, adduct | chemistry): one multinomial LightGBM over N_CLS joint
     (polarity, adduct) classes (CLASSES), trained on unique (structure, library, adduct) tuples of library spectra of
     structures whose work/split.parquet fold == 'train' ONLY (target = the adduct, never train membership). The spectral
     library id is a categorical training covariate and is MARGINALISED at inference (uniform mixture over MARG_LIBS)
     -> library annotation policy (e.g. lib 0 labels [2M+Na]+ but never [M-H2O+H]+) is not read as chemistry.
     Cross-fitted: K models; a structure is always predicted by the model whose training set excluded its key-hash fold
     (key_fold of the score key) -> library structures and COCONUT structures are both predicted out-of-sample; the
     SAME function (predict_lp) fills the pool table (by pid) and runs on the fly for generated candidates.
  2. hand-made query-signed consistency crosses: query adduct flags in {-1, 0, +1} (e.g. +1 if [M+H]+ observed, -1 if
     only metal / NH4 adducts in positive mode, 0 if no positive spectrum) times candidate ionization chemistry
     (strongest basic / acidic site class, permanent cation, O-richness without a base, alcohols).

Per candidate (query items = distinct (polarity, adduct) classes of the query spectra):
  ion_lpj   mean_items log P(pol, adduct | cand)     + _rank, _gap (to query max), _fgap (to same-formula max)
  ion_lpc   mean_items log P(adduct | pol, cand)     + _rank, _gap, _fgap, _min (worst item), _rel (item vs the
                                                       candidate's own most likely adduct of that polarity)
  ion_lpp   mean_pols  log P(pol | cand)             + _gap
  ion_x_*   base, acid, perm, metal, h2o, h2oe crosses
Record (ION_FIELDS) = intrinsic chemistry of the largest fragment, neutralised (Uncharger) and RDKit-canonical tautomer
(representation-invariant: a function of the structure, not of how a source drew it), SMARTS counts + descriptors.
Resources: res/ionize/{pool_ionrec.npy, pool_lp.npy (by pid), model_k*.txt, meta.json} built by res_ionize.py.

--------------------------------------------------------------------------------------------------------------- NOTES
Decision log (kept here so an interrupted session can resume):
 * attempt 1 (killed by a network outage) wrote the ion record + key_fold + res_ionize.py --step rec (pool 710,701
   records, ~12 min on 4 procs; train records reuse the pool record by score key: all 274,186 train keys are pool keys).
 * attempt 2: chemfeat records are NOT used (computed on the raw drawn SMILES -> charge / tautomer drawing conventions of
   a source could leak); the ion record covers charge_pos/quat/basic/acid/OH/N/O/logp/tpsa. Classes: joint
   (polarity, adduct) = the 10 test adducts + [M]+, [2M+H]+, [2M+Na]+, [M+2H]2+, [M+C2H4O2-H]-, [2M-H]- + one
   'other' per polarity (18). Training rows = unique (sid, lib, class) of fold=='train' structures (~592k); lib 9
   (Enveda timsTOF, == np fold only) is never in training. K = 3 cross-fit folds. Marginalise over libs 0..7 uniformly
   (libs 8 / 10 are tiny). Raw candidate chemistry is NOT emitted as a feature (a query-independent chemistry prior is
   the provenance risk "looks like a library structure"); only query-conditional quantities.
 * fit (res_ionize.py --step fit, 4 threads, ~36 min on the loaded machine): best_iter 280/356/364; OOF multi-logloss
   1.289 vs lib-only class prior 1.579 (chemistry is informative for every class except [M-H2O-H]-, n=177).
   gate_fam: 60 queries, 0 failures. build: ~75-125 ms/q with the per-process generated-record cache; COLD cost
   (deployment, no reuse) ~316 ms/q on the loaded machine (18 generated cands/q; ~5-8 ms ion_record + ~8 ms model
   prediction (8 libs x ~330 iters x 18 classes) per generated candidate) -> above the ~150 ms budget.
 * probe_ionize_prov.py (c2 queries, within-query AUC train-derived vs COCONUT DECOYS; 0.5 = provenance-blind):
   ion_lpj 0.506 (truth-vs-decoy AUC 0.630), ion_lpp 0.485, ion_x_acid 0.504; leaning: ion_lpc 0.536,
   ion_lpc_fgap 0.553, ion_x_base 0.543 (basic N is more common among library structures); x_h2o / h2oe / metal /
   perm carry ~no signal (truth AUC 0.50-0.51).
 * ionize_v1 (18 feats, 6,937 groups): ALL all +0.0014 [-0.0027, +0.0053]; np ALL +0.0245 [+0.012, +0.037], np C2FAM
   +0.026 [+0.010, +0.043]; nplib ALL -0.0020 [-0.006, +0.002]; C2FAM_wt all -0.005 [-0.015, +0.006]; provenance
   diag neutral (train 0.9856 -> 0.9863, coconut 0.9551 -> 0.9557).
 * v2_lean (11: lp* without fgap + x_acid): all ALL +0.0010, np +0.0075, nplib +0.0001.  v3_joint (11: lpj*, lpp*,
   x_* without x_base; the provenance-conservative set): all ALL -0.0002, np +0.0074.
   SEEDS (evalfe seed 0/1/2, same 6,937 groups): v1 all ALL +0.0014/+0.0005/+0.0049, np ALL +0.0245/+0.0073/+0.0120,
   all C2FAM +0.0001/-0.0006/+0.0045; v3 all ALL -0.0002/-0.0002/+0.0047, np -0.0014(s1)/+0.0173(s2).
   Reference noise level (fams/isomer_null iid16 control, 4.4k groups): all ALL -0.0025/-0.0038/-0.0008, np ALL
   +0.008/-0.012/+0.010 -> np single-seed deltas of +-0.015 are ranker-seed noise; v1 is consistently >= 0.
 * m2 model (res/ionize_m2, fams/ionize_m2.py alias): lr 0.2, early stop 20 -> best_iter 123/126/147, OOF logloss
   1.314 (m1 1.289); m1-vs-m2 per-class P correlation 0.82-0.98 for the main classes. Cold cost 249 ms/q (m1 316) on
   the loaded machine; remaining cost is ion_record (~6.5 ms/mol, 3.7 ms of it = tautomer canonicalisation).
   ionize_v4_m2 (m2 model, all 18 feats, same 6,937 groups, seeds 0/1/2): all ALL -0.0018/-0.0032/+0.0000, np ALL
   +0.0064/+0.0143/+0.0045, all C2FAM -0.0013/-0.0052/+0.0002 -> consistently below m1 (v1). DECISION: keep m1
   (res/ionize, lr 0.08) and the full 18-feature set (v1); m2 resources + alias deleted (reproduce with
   res_ionize.py --step fit --out ionize_m2 --lr 0.2 --es 20). The cost saving of m2 (~20%) does not pay for the
   loss; the cost is dominated by ion_record of generated candidates anyway.
 * interim v1 on 13,206 groups (seed 0): all ALL -0.0016 [-0.0045, +0.0014], C2FAM -0.0020, C2FAM_wt -0.0034, np ALL
   +0.0025, np C2FAM -0.0046, c1 np +0.0187; provenance: train 0.9877 -> 0.9866, coconut 0.9583 -> 0.9545 (the
   variant loses MORE against COCONUT decoys: no leak signature, but no gain either). The early np gain was seed /
   sample noise. Probe on 10,202 c2 queries: lpc* lean (tr_co 0.55), lpj 0.51, x_base 0.54.
   Follow-up idea (not run, out of variant budget): proper library-mixture likelihood of the query's JOINT adduct set,
   sum_l pi_l prod_items P(a | x, l) (all spectra of a query come from one library / instrument), instead of the
   mean of per-item marginals; needs per-lib predictions (on the fly for pool candidates too, ~8x rows).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, 'res', 'ionize')          # ion records (pool_ionrec.npy)
MODEL_DIR = RES                                   # models + pool_lp.npy (an evaluation alias may repoint it)

# ------------------------------------------------------------------------------------------------ ionization record
_SM = {
    # permanent / fixed charges (after neutralisation only these remain)
    'perm_pos': '[+;H0;!$([+]~[-]);!$([N+](=O)[O-]);!$([#7+][O-])]',
    'perm_neg': '[-;!$([-]~[+])]',
    # bases
    'am_prim': '[NX3;H2;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-a);!$(N-[#7,#8,#16]);!$(N-C=[C,N])]',
    'am_sec': '[NX3;H1;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-a);!$(N-[#7,#8,#16]);!$(N-C=[C,N])]',
    'am_tert': '[NX3;H0;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-a);!$(N-[#7,#8,#16]);!$(N-C=[C,N])]',
    'amidine': '[NX3;!$(N-C=O)][CX3;!a;!$(C=O)]=[NX2;!a;!$(N-O)]',
    'guanidine': '[NX3][CX3;!a](=[NX2;!a])[NX3]',
    'pyr_n': '[nX2;r6;+0]',
    'azole_n': '[nX2;r5;+0]',
    'imid_n': '[nX2;r5;+0]:[c,n]:[nX3;r5]',
    'aniline': '[NX3;!$(N-[#6,#16]=[O,S,N]);!$(N-S(=O)=O);!$(N-[#7,#8])]-a',
    'amide': '[NX3][CX3]=[OX1]',
    'nitro_nox': '[#7+][O-]',
    'arom_nh': '[nH]',
    # acids
    'cooh': '[CX3](=O)[OX2H1,OX1-]',
    'so3h': '[SX4](=O)(=O)[OX2H1,OX1-]',
    'po3h': '[PX4](=O)[OX2H1,OX1-]',
    'phenol': '[OX2H1]c',
    'catechol': '[OX2H1]c:c[OX2H1]',
    'phenol_o_co': '[OX2H1]c:a~[#6]=O',
    'phenol_p_co': '[OX2H1]c:a:a:a~[#6]=O',
    'enol': '[OX2H1][CX3]=[CX3]',
    'b_dicarb': '[CX3](=O)[CX4;H1,H2][CX3]=O',
    'imide': '[CX3](=O)[NX3H1][CX3]=O',
    'sulfonamide_nh': '[NX3;H1,H2]S(=O)=O',
    'thiol': '[SX2H1]',
    # alcohols / sugars
    'oh_prim': '[OX2H1][CX4H2]',
    'oh_sec': '[OX2H1][CX4H1]',
    'oh_tert': '[OX2H1][CX4H0]',
    'oh_allyl_benzyl': '[OX2H1][CX4][c,$(C=C)]',
    'oh_b_carbonyl': '[OX2H1][CX4][CX4][CX3]=O',
    'hemiacetal': '[OX2H1][CX4][OX2]',
    'oh_all': '[OX2H1]',
    'nh_all': '[#7;!H0]',
    # carbonyl / other oxygen
    'ester': '[#6][CX3;!R](=O)[OX2][#6]',
    'lactone': '[#6][CX3;R](=O)[OX2;R][#6]',
    'ketone': '[#6][CX3](=O)[#6]',
    'aldehyde': '[CX3H1](=O)[#6]',
    'ether': '[OX2;!$(O-[#6]=O);!$(O-[#15,#16])]([#6])[#6]',
    'methoxy': '[CH3][OX2][#6]',
    'epoxide': '[OX2;r3]',
    'carbonyl_conj': '[CX3](=O)[c,$(C=C)]',
    'sulfur_ox': '[SX3,SX4]=O',
    'thioether': '[SX2]([#6])[#6]',
}
_DESC = ['n_C', 'n_H', 'n_N', 'n_O', 'n_S', 'n_P', 'n_F', 'n_Cl', 'n_Br', 'n_I', 'n_heavy', 'mw', 'logp', 'mr', 'tpsa',
         'hbd', 'hba', 'n_rotb', 'fsp3', 'n_ring', 'n_arom_ring', 'frac_arom', 'sugar_ring', 'net_charge',
         'o_per_c', 'n_per_c', 'basic_class', 'acid_class', 'polyol_nobase', 'amine_any', 'acid_any']
ION_FIELDS: List[str] = list(_SM) + _DESC
IRI = {f: i for i, f in enumerate(ION_FIELDS)}
_P: Dict[str, object] = {}


TAUT_MAX = 32          # tautomer enumeration budget (99.2% identical to the unbounded canonicaliser, ~5 ms/mol)


def _taut(S):
    te = S.TautomerEnumerator()
    te.SetMaxTautomers(TAUT_MAX); te.SetMaxTransforms(TAUT_MAX)
    return te


def _rd():
    if not _P:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        _P.update(Chem=Chem, Crippen=Crippen, R=rdMolDescriptors, lfc=rdMolStandardize.LargestFragmentChooser(),
                  unc=rdMolStandardize.Uncharger(), taut=_taut(rdMolStandardize),
                  pat={k: Chem.MolFromSmarts(v) for k, v in _SM.items()})
        bad = [k for k, v in _P['pat'].items() if v is None]
        assert not bad, bad
    return _P


def _sugar_rings(mol) -> int:
    """5/6-membered rings with exactly one ring O, all other ring atoms sp3 C, >= 2 ring C carrying an exocyclic O."""
    n = 0
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        at = [mol.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetSymbol() == 'O' for a in at) != 1:
            continue
        if any(a.GetSymbol() not in ('C', 'O') or a.GetIsAromatic() for a in at):
            continue
        rs = set(ring); k = 0
        for a in at:
            if a.GetSymbol() != 'C':
                continue
            if any(nb.GetSymbol() == 'O' and nb.GetIdx() not in rs and
                   mol.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 1.0 for nb in a.GetNeighbors()):
                k += 1
        n += k >= 2
    return n


def std_mol(smiles: str):
    """Representation-invariant form: largest fragment -> neutralised -> RDKit canonical tautomer (the metric's
    tautomer canonicaliser), so the record is a function of the structure, not of how a source drew it."""
    p = _rd(); Chem = p['Chem']
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = p['unc'].uncharge(p['lfc'].choose(mol))
    except Exception:
        pass
    try:
        mol = p['taut'].Canonicalize(mol)
    except Exception:
        pass
    return mol


def ion_record(smiles: str) -> np.ndarray:
    """Ionization record of one structure (float32, len(ION_FIELDS)); zeros when RDKit fails."""
    out = np.zeros(len(ION_FIELDS), np.float32)
    try:
        p = _rd()
        mol = std_mol(smiles)
        if mol is None:
            return out
        for k, pat in p['pat'].items():
            out[IRI[k]] = len(mol.GetSubstructMatches(pat, uniquify=True, maxMatches=1000))
        cnt: Dict[str, int] = {}
        nH = 0; narom = 0; chg = 0
        for a in mol.GetAtoms():
            s = a.GetSymbol(); cnt[s] = cnt.get(s, 0) + 1
            nH += a.GetTotalNumHs(); narom += a.GetIsAromatic(); chg += a.GetFormalCharge()
        R = p['R']
        nhv = mol.GetNumHeavyAtoms(); nC = cnt.get('C', 0)
        vals = dict(n_C=nC, n_H=nH, n_N=cnt.get('N', 0), n_O=cnt.get('O', 0), n_S=cnt.get('S', 0), n_P=cnt.get('P', 0),
                    n_F=cnt.get('F', 0), n_Cl=cnt.get('Cl', 0), n_Br=cnt.get('Br', 0), n_I=cnt.get('I', 0), n_heavy=nhv,
                    mw=R.CalcExactMolWt(mol), logp=p['Crippen'].MolLogP(mol), mr=p['Crippen'].MolMR(mol),
                    tpsa=R.CalcTPSA(mol), hbd=R.CalcNumHBD(mol), hba=R.CalcNumHBA(mol),
                    n_rotb=R.CalcNumRotatableBonds(mol), fsp3=R.CalcFractionCSP3(mol),
                    n_ring=mol.GetRingInfo().NumRings(), n_arom_ring=R.CalcNumAromaticRings(mol),
                    frac_arom=narom / max(nhv, 1), sugar_ring=_sugar_rings(mol), net_charge=chg,
                    o_per_c=cnt.get('O', 0) / max(nC, 1), n_per_c=cnt.get('N', 0) / max(nC, 1))
        for k, x in vals.items():
            out[IRI[k]] = x
        g = lambda k: out[IRI[k]]
        # strongest basic site: 5 permanent cation, 4 amidine/guanidine, 3 aliphatic amine, 2 pyridine/imidazole,
        # 1 aniline / other azole N, 0 none
        basic = (5 if g('perm_pos') > 0 else 4 if g('amidine') + g('guanidine') > 0 else
                 3 if g('am_prim') + g('am_sec') + g('am_tert') > 0 else 2 if g('pyr_n') + g('imid_n') > 0 else
                 1 if g('aniline') + g('azole_n') > 0 else 0)
        # strongest acidic site: 5 sulfonic/phosphoric, 4 carboxylic, 3 imide / b-dicarbonyl / sulfonamide / enol /
        # conjugated phenol, 2 phenol, 1 thiol / arom NH, 0 none
        acid = (5 if g('so3h') + g('po3h') > 0 else 4 if g('cooh') > 0 else
                3 if g('imide') + g('b_dicarb') + g('sulfonamide_nh') + g('enol') + g('phenol_o_co') + g('phenol_p_co') > 0 else
                2 if g('phenol') > 0 else 1 if g('thiol') + g('arom_nh') > 0 else 0)
        out[IRI['basic_class']] = basic; out[IRI['acid_class']] = acid
        out[IRI['amine_any']] = float(basic >= 3)
        out[IRI['acid_any']] = float(acid >= 2)
        out[IRI['polyol_nobase']] = float(g('oh_all') >= 3 and basic < 2)
    except Exception:
        return np.zeros(len(ION_FIELDS), np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def key_fold(key: str, k: int) -> int:
    """Cross-fitting fold of a structure = hash of its score key (identical rule for every structure)."""
    return int.from_bytes(hashlib.blake2b(('ionize:' + str(key)).encode(), digest_size=4).digest(), 'little') % k


# ------------------------------------------------------------------------------------------------ adduct classes
POS_CLS = ['[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M]+', '[2M+H]+', '[2M+Na]+',
           '[M+2H]2+']
NEG_CLS = ['[M-H]-', '[M+CH2O2-H]-', '[M+Cl]-', '[M+C2H4O2-H]-', '[2M-H]-', '[M-H2O-H]-']
CLASSES = POS_CLS + ['<pos-other>'] + NEG_CLS + ['<neg-other>']
N_CLS = len(CLASSES)
CIX = {c: i for i, c in enumerate(CLASSES)}
POS_IX = np.array([CIX[c] for c in POS_CLS + ['<pos-other>']])
NEG_IX = np.array([CIX[c] for c in NEG_CLS + ['<neg-other>']])
_POS_SET = set(POS_IX.tolist())
ALIAS = {'[M+HCOO]-': '[M+CH2O2-H]-', '[M+FA-H]-': '[M+CH2O2-H]-', '[M+CH3COO]-': '[M+C2H4O2-H]-',
         '[M+Hac-H]-': '[M+C2H4O2-H]-', '[M+H-H2O]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+',
         '[M-H-H2O]-': '[M-H2O-H]-'}
K_FOLD = 3
MARG_LIBS = (0, 1, 2, 3, 4, 5, 6, 7)
FEAT_COLS = ION_FIELDS + ['lib']


def adduct_class(adduct: str, mode: int) -> int:
    """Joint (polarity, adduct) class; unknown adducts -> the 'other' class of the spectrum's polarity."""
    a = str(adduct).strip()
    a = ALIAS.get(a, a)
    if a in CIX:
        return CIX[a]
    return CIX['<pos-other>'] if int(mode) > 0 else CIX['<neg-other>']


# ------------------------------------------------------------------------------------------------ learned prior
_M: Dict[str, object] = {}


def load_models(res_dir: Optional[str] = None):
    """K cross-fit boosters + metadata; cached per process."""
    res_dir = res_dir or MODEL_DIR
    if 'boost' not in _M:
        import lightgbm as lgb
        meta = json.load(open(os.path.join(res_dir, 'meta.json')))
        assert meta['classes'] == CLASSES and meta['feat_cols'] == FEAT_COLS and meta['k'] == K_FOLD
        _M['boost'] = [lgb.Booster(model_file=os.path.join(res_dir, f'model_k{k}.txt')) for k in range(K_FOLD)]
        _M['meta'] = meta
    return _M['boost']


def predict_lp(recs: np.ndarray, folds: np.ndarray, boosters=None, threads: int = 1) -> np.ndarray:
    """log P(class | chemistry), library-marginalised (uniform over MARG_LIBS); each row is predicted by the booster of
    its cross-fit fold. recs (n, len(ION_FIELDS)) float32, folds (n,) int -> (n, N_CLS) float32."""
    boosters = boosters or load_models()
    recs = np.asarray(recs, np.float32)
    folds = np.asarray(folds)
    out = np.zeros((len(recs), N_CLS), np.float64)
    nl = len(MARG_LIBS)
    for k in range(K_FOLD):
        ii = np.flatnonzero(folds == k)
        if not len(ii):
            continue
        X = np.concatenate([np.repeat(recs[ii], nl, 0), np.tile(np.asarray(MARG_LIBS, np.float32), len(ii))[:, None]], 1)
        P = np.asarray(boosters[k].predict(X, num_threads=threads), np.float64).reshape(len(ii), nl, N_CLS).mean(1)
        out[ii] = np.log(np.clip(P, 1e-9, 1.0))
    return out.astype(np.float32)


_S: Dict[str, object] = {}
GEN_CACHE_MAX = 200000


def prepare(res=None):
    _S['pool_rec'] = np.load(os.path.join(RES, 'pool_ionrec.npy'), mmap_mode='r')
    _S['pool_lp'] = np.load(os.path.join(MODEL_DIR, 'pool_lp.npy'), mmap_mode='r')
    _S['gen'] = {}
    load_models()


def cand_tables(v):
    """(ion records (n, F), log P (n, N_CLS)) of a QueryView's candidates: pool rows by pid lookup, generated rows from
    their SMILES / key with the same functions that built the pool tables (row-wise: a row's value never depends on
    the other rows; the per-process cache only avoids recomputation)."""
    if 'pool_lp' not in _S:
        prepare()
    n = v.n
    R = np.zeros((n, len(ION_FIELDS)), np.float32); LP = np.zeros((n, N_CLS), np.float32)
    pi = np.flatnonzero(v.pid >= 0)
    if len(pi):
        R[pi] = _S['pool_rec'][v.pid[pi]]; LP[pi] = _S['pool_lp'][v.pid[pi]]
    gi = np.flatnonzero(v.pid < 0)
    if len(gi):
        c = _S['gen']
        if len(c) > GEN_CACHE_MAX:
            c.clear()
        todo = sorted(set((v.smiles[i], v.key[i]) for i in gi if (v.smiles[i], v.key[i]) not in c))
        if todo:
            recs = np.stack([ion_record(s) for s, _ in todo])
            lps = predict_lp(recs, np.array([key_fold(k, K_FOLD) for _, k in todo]))
            for t, ck in enumerate(todo):
                c[ck] = (recs[t], lps[t])
        for i in gi:
            R[i], LP[i] = c[(v.smiles[i], v.key[i])]
    return R, LP


# ------------------------------------------------------------------------------------------------ family
def query_items(spectra):
    """Distinct (polarity, adduct) classes of the query + query-level adduct flags."""
    cls = sorted(set(adduct_class(s['adduct'], s['mode']) for s in spectra))
    ads = set(CLASSES[c] for c in cls)
    has_pos = any(c in _POS_SET for c in cls); has_neg = any(c not in _POS_SET for c in cls)
    q = dict(has_pos=has_pos, has_neg=has_neg, H='[M+H]+' in ads, Mplus='[M]+' in ads, MmH='[M-H]-' in ads,
             metal=bool(ads & {'[M+Na]+', '[M+K]+', '[M+NH4]+'}),
             h2o=bool(ads & {'[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-'}),
             anion=bool(ads & {'[M+CH2O2-H]-', '[M+Cl]-', '[M+C2H4O2-H]-'}))
    return cls, q


def _gap(x):
    x = np.asarray(x, np.float64)
    return x - x.max()


def _fgap(x, formula):
    """x minus the max of x over the candidates with the same formula string (order-invariant)."""
    x = np.asarray(x, np.float64)
    gm: Dict[str, float] = {}
    for f, val in zip(formula, x):
        if f not in gm or val > gm[f]:
            gm[f] = val
    return x - np.array([gm[f] for f in formula])


NAMES = sorted(['ion_lpj', 'ion_lpj_rank', 'ion_lpj_gap', 'ion_lpj_fgap',
                'ion_lpc', 'ion_lpc_rank', 'ion_lpc_gap', 'ion_lpc_fgap', 'ion_lpc_min', 'ion_lpc_rel',
                'ion_lpp', 'ion_lpp_gap',
                'ion_x_base', 'ion_x_acid', 'ion_x_perm', 'ion_x_metal', 'ion_x_h2o', 'ion_x_h2oe'])


def compute(v) -> Dict[str, np.ndarray]:
    from ctxlib import _rank_norm
    n = v.n
    if n == 0 or not len(v.spectra):
        return {k: np.zeros(n, np.float32) for k in NAMES}
    R, LP = cand_tables(v)
    lp = LP.astype(np.float64)
    cls, q = query_items(v.spectra)
    P = np.exp(lp)
    pol_lm = {+1: np.log(np.clip(P[:, POS_IX].sum(1), 1e-12, None)),
              -1: np.log(np.clip(P[:, NEG_IX].sum(1), 1e-12, None))}
    pol_best = {+1: lp[:, POS_IX].max(1), -1: lp[:, NEG_IX].max(1)}
    J, C, REL, pols = [], [], [], set()
    for c in cls:
        pol = +1 if c in _POS_SET else -1
        pols.add(pol)
        J.append(lp[:, c]); C.append(lp[:, c] - pol_lm[pol]); REL.append(lp[:, c] - pol_best[pol])
    J = np.stack(J, 1); C = np.stack(C, 1); REL = np.stack(REL, 1)
    lpp = np.mean([pol_lm[p] for p in sorted(pols)], 0)
    lpj = J.mean(1); lpc = C.mean(1)
    out = {'ion_lpj': lpj, 'ion_lpj_rank': _rank_norm(lpj), 'ion_lpj_gap': _gap(lpj), 'ion_lpj_fgap': _fgap(lpj, v.formula),
           'ion_lpc': lpc, 'ion_lpc_rank': _rank_norm(lpc), 'ion_lpc_gap': _gap(lpc), 'ion_lpc_fgap': _fgap(lpc, v.formula),
           'ion_lpc_min': C.min(1), 'ion_lpc_rel': REL.mean(1), 'ion_lpp': lpp, 'ion_lpp_gap': _gap(lpp)}
    g = lambda k: R[:, IRI[k]].astype(np.float64)
    qb = 1.0 if q['H'] else (-1.0 if (q['has_pos'] and q['metal'] and not q['Mplus']) else 0.0)
    qa = 1.0 if q['MmH'] else (-1.0 if (q['has_neg'] and q['anion']) else 0.0)
    qp = 1.0 if q['Mplus'] else (-1.0 if q['has_pos'] else 0.0)
    nobase = (g('basic_class') < 3).astype(np.float64)
    out['ion_x_base'] = qb * g('basic_class')
    out['ion_x_acid'] = qa * g('acid_class')
    out['ion_x_perm'] = qp * (g('perm_pos') > 0)
    out['ion_x_metal'] = float(q['metal']) * np.minimum(g('n_O'), 15.0) / 15.0 * nobase
    out['ion_x_h2o'] = float(q['h2o']) * np.minimum(g('oh_all'), 6.0)
    out['ion_x_h2oe'] = float(q['h2o']) * np.minimum(g('oh_tert') + g('oh_allyl_benzyl') + g('hemiacetal') +
                                                      g('oh_b_carbonyl'), 4.0)
    return {k: np.nan_to_num(np.asarray(out[k], np.float64), nan=0.0, posinf=0.0, neginf=-30.0).astype(np.float32)
            for k in NAMES}
