"""PROP-059: 攻めの本線 (scripts/p042_make_nb.py の出力 = 提出した casmi26-p042-src v2 と同じセル) の cell 19 の fuse2 を
metric-identity fusion (公開 uninhibitedscholar/enveda-casmi-2026-w80-samanyu-flexon-lb-0-440 v1 の code 9、Apache 2.0) に置き換える。

採点経路の変更 (cell 19、出現数を assert):
  `def fuse2(..., n=80)` の本体 (MF_OLD) → 移植元の helper 3 個 (canonicalize_smiles_to_ik14・heavy_atom_composition・metric_identity) +
  新しい fuse2 (MF_NEW)。移植元との差は n の既定値 (FUSE_N → 80 の literal、本線の値) と見出しのコメントだけ。
  移植元の safe_extend・first_ranks・assert_monotone は V1.1 の最終 pass 用で fuse2 から呼ばれないので持ち込まない。
採点経路の外: cell 19 の直後 (PROP-042 の健全性セルの後) に PROP-059 の健全性セル (旧 fuse2 との差・まとまった票・key None を記録)。
usage: .venv/bin/python scripts/p059_make_nb.py --out <dir> --slug <kernel slug>
"""
import argparse, difflib, hashlib, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell

TAG = '# [PROP-059 追加'
P042_PUSHED = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p042-src/casmi26-p042.ipynb')   # LB 0.438 の版の置き場

MF_OLD = '''def fuse2(v_smis, e_smis, e_keys, n=80):
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]
'''

# 移植元 (uninhibitedscholar v1 code 9) の行をそのまま。fuse2 の n の既定値だけ本線の 80
MF_NEW = '''# [PROP-059 置換: fuse2 を metric-identity fusion に (公開 uninhibitedscholar w80-samanyu-flexon v1 の code 9 から、Apache 2.0)]
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()
def canonicalize_smiles_to_ik14(smiles: str) -> str:
    """Canonicalize SMILES to InChIKey14, or None if parsing fails.

    Stereochemistry is removed *before* the tautomer canonicalization, not left to fall out of
    the InChIKey14 truncation afterwards. Truncating to InChIKey14 discards the stereo block, so
    it looks like it should already make stereochemistry free -- but the canonicalization runs
    first, and `TautomerEnumerator` will not move a double bond whose position a neighbouring
    stereocentre constrains. The same skeleton drawn with and without that stereocentre can
    therefore land on two different canonical tautomers, and different tautomers are different
    connectivity, which is the part of the InChIKey14 that survives truncation. Stripping first
    makes the canonical form depend only on the skeleton, which is what the competition promises.

    Both the answer key and the submission go through this function, so the two sides can never
    be treated asymmetrically.
    """
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        return inchikey[:14]
    # RDKit's MolSanitizeException family subclasses ValueError; RuntimeError covers the C++
    # layer and TypeError covers Boost.Python argument errors. One participant's malformed
    # SMILES must never take the whole scoring run down, so a failure here is just a non-match.
    except (ValueError, RuntimeError, TypeError):
        return None

def heavy_atom_composition(smiles: str):
    """Heavy-atom element counts (excluding H, ignoring charge) as a hashable key, or None
    if parsing fails.

    Cheap (no tautomer enumeration) -- used to gate the expensive canonicalization. Anything
    that shares an InChIKey14 with an accepted structure has the same heavy-atom skeleton, so
    a heavy-atom-composition mismatch lets us skip canonicalization with no change to any
    score. We deliberately do NOT gate on full molecular formula: protomers / charge variants
    (e.g. a zwitterion C(=O)[O-]...[N+] vs its neutral-acid protomer C(=O)O...[N+]) share an
    InChIKey14 but differ in H count and charge, so a formula gate would wrongly reject them.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != 'H':
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))

@lru_cache(maxsize=150000)
def metric_identity(smiles):
    key = canonicalize_smiles_to_ik14(smiles)
    return (key, heavy_atom_composition(smiles)) if key else None

def fuse2(v_smis, e_smis, e_keys, n=80):
    sc, smi_of = {}, {}
    for candidates, weight in ((v_smis, 1.0), (e_smis, ALPHA)):
        seen = set()
        for s in candidates:
            k = metric_identity(s)
            if k is None or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + weight / (KRR + len(seen))
            smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    smis = [smi_of[k] for k in order]
    return smis, [chem.score_key(s) or s for s in smis], [sc[k] for k in order]
'''

# 健全性セル: 旧 fuse2 (MF_OLD を別名で) と新 fuse2 を同じ入力に当てて差を数える。記録してから assert。採点の経路は変えない
HEALTH = '''# [PROP-059 追加] metric-identity fusion の健全性 — 記録してから assert。採点の経路は変えない
_OLD_SRC = ''' + repr(MF_OLD.replace('def fuse2(', 'def _p59_fuse2_old(')) + '''
_p59ns = {'chem': chem, 'KRR': KRR, 'ALPHA': ALPHA}
exec(_OLD_SRC, _p59ns)
_fuse2_old = _p59ns['_p59_fuse2_old']
_n_call = _n_diff_fused = _n_diff_fused25 = _n_empty = _n_votes_old = _n_votes_new = _n_none = _n_cand = 0
for _mid, _s in zip(v4.molecule_id, v4.smiles):
    _e = ENG.get(str(_mid))
    if not (_e and _e.get('smiles')):
        continue
    _vs = [x for x in _s.split(';') if x and x != 'CCO']
    _n_call += 1
    _a = _fuse2_old(_vs, _e['smiles'], _e['keys'])[0]
    _b = fuse2(_vs, _e['smiles'], _e['keys'])[0]
    _n_diff_fused += int(_a != _b); _n_diff_fused25 += int(_a[:25] != _b[:25]); _n_empty += int(not _b)
    _n_cand += len(_vs) + len(_e['smiles'])
    _n_none += sum(metric_identity(x) is None for x in list(_vs) + list(_e['smiles']))
    _n_votes_old += len({chem.score_key(x) or x for x in _vs}) + len({k for k in _e['keys'] if k})
    _n_votes_new += len({metric_identity(x) for x in _vs} - {None}) + len({metric_identity(x) for x in _e['smiles']} - {None})
P59_H = dict(n_fuse_mol=_n_call, n_mol_fused_list_changed=_n_diff_fused, n_mol_fused_top25_changed=_n_diff_fused25,
             n_mol_fused_empty=_n_empty, n_cand=_n_cand, n_cand_key_none=_n_none,
             n_unique_votes_old=_n_votes_old, n_unique_votes_new=_n_votes_new,
             metric_identity_cache=str(metric_identity.cache_info()))
json.dump(P59_H, open('p059_health.json', 'w'), indent=1)
print('[p059] HEALTH', json.dumps(P59_H), flush=True)
_p59_bad = []
if _n_call and _n_empty: _p59_bad.append(f'融合後の list が空の分子が {_n_empty}')
if _n_cand and _n_none > 0.05 * _n_cand: _p59_bad.append(f'metric_identity が None の候補が 5% 超 ({_n_none}/{_n_cand})')
if _sig != '654e030e4173780e945252b4a5adf70b' and _n_call < 0.5 * te.molecule_id.nunique(): _p59_bad.append('hidden で fuse2 を通る分子が半数未満')
print('[p059] HEALTH_FAIL' if _p59_bad else '[p059] HEALTH_OK', _p59_bad)
assert not _p59_bad, _p59_bad
'''


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def code_srcs(nb):
    return [src(c) for c in nb['cells'] if c['cell_type'] == 'code']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    d = tempfile.mkdtemp(prefix='p059_p042_')
    subprocess.run([sys.executable, os.path.join(HERE, 'p042_make_nb.py'), '--out', d, '--slug', 'casmi26-p042-src'],
                   check=True, stdout=subprocess.DEVNULL)
    nb = json.load(open(os.path.join(d, 'casmi26-p042.ipynb')))
    md = json.load(open(os.path.join(d, 'kernel-metadata.json')))
    # 土台 = LB 0.438 の版と同じコードセルであること (identity)
    assert code_srcs(nb) == code_srcs(json.load(open(P042_PUSHED))), 'p042_make_nb の出力が push した p042-src と違う'
    cells = nb['cells']
    i19 = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# [PROP-042 置換')]
    ih = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# [PROP-042 追加] ①')]
    assert len(i19) == 1 and len(ih) == 1 and ih[0] == i19[0] + 1, (i19, ih)
    c19 = src(cells[i19[0]])
    assert c19.count(MF_OLD) == 1, 'cell 19 に旧 fuse2 がちょうど 1 回ない'
    n19 = c19.replace(MF_OLD, MF_NEW)
    for s in (n19, HEALTH):
        compile(s, 'cell', 'exec')
    out = []
    for i, c in enumerate(cells):
        if i == i19[0]:
            out.append(code_cell(n19))
        elif i == ih[0]:
            out += [c, code_cell(HEALTH)]
        else:
            out.append(c)
    base_kept = [sha(src(c)) for i, c in enumerate(cells) if i != i19[0]]
    kept = [sha(src(c)) for c in out if not src(c).startswith(TAG) and src(c) != n19]
    assert kept == base_kept, '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p059.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    diff = ''.join(difflib.unified_diff(c19.splitlines(True), n19.splitlines(True), 'p042_cell19', 'p059_cell19'))
    open(os.path.join(a.out, 'diff_vs_p042.txt'), 'w').write(diff)
    info = dict(arm='A+p4+q1q2+mf', slug=a.slug, base='p042_make_nb.py (= casmi26-p042-src v2 のコードセル)', n_cells_base=len(cells),
                n_cells_out=len(out), replaced={'cell19': dict(orig=sha(c19), new=sha(n19))}, added=[sha(HEALTH)],
                mf_old=sha(MF_OLD), mf_new=sha(MF_NEW))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
