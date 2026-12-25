"""PROP-073: 既知構造の修飾 1 手 (分子式が変わる付け外し) の列挙。表は experiments/evidence/p073-prereg/rules.json と同じ。

stereo 除去 → Kekulé 形・H は暗黙 (PROP-037 の prep と同じ規則) で扱う。
  付ける: 部位原子 (H を持つ) の H 1 つを基に置き換える (基の結合点 * の隣の原子と単結合)
  外す : 部位原子-基の環外の単結合を切り、基の側の断片 (結合点 * つき canonical) が表の基と一致し、
         残る側の結合点が付ける部位の規則を満たすときだけ、基を除いて H に戻す
  h2   : 付ける = 非芳香族 C=C を単結合に / 外す = 両端の C が H を持つ非芳香族 C-C を二重結合に (芳香族化したら捨てる)
付ける/外すは同じ規則なので可逆 (種 s から 1 手で q ⇔ q から 1 手で s)。陽性対照は p073_reach.py の control。
"""
from __future__ import annotations

from collections import Counter

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

MODS = {
    'hex': ('C6H10O5', ['*C1OC(CO)C(O)C(O)C1O'], ('OH', 'NH', 'arCH')),
    'dhex': ('C6H10O4', ['*C1OC(C)C(O)C(O)C1O'], ('OH', 'NH', 'arCH')),
    'pent': ('C5H8O4', ['*C1OCC(O)C(O)C1O', '*C1OC(CO)C(O)C1O', '*C1OCC(O)(CO)C1O'], ('OH', 'NH', 'arCH')),
    'glca': ('C6H8O6', ['*C1OC(C(=O)O)C(O)C(O)C1O'], ('OH', 'NH', 'arCH')),
    'me': ('CH2', ['*C'], ('OH', 'NH', 'SH')),
    'oh': ('O', ['*O'], ('CH',)),
    'ac': ('C2H2O', ['*C(C)=O'], ('OH', 'NH')),
    'pre': ('C5H8', ['*CC=C(C)C'], ('arCH', 'OH')),
    'sulf': ('SO3', ['*S(=O)(=O)O'], ('OH',)),
    'h2': ('H2', [], ()),
}
SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE


def fdict(f: str) -> Counter:
    import re
    c = Counter()
    for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        c[e] += int(n) if n else 1
    return c


DELTA = {k: fdict(v[0]) for k, v in MODS.items()}


def fstr(c: Counter) -> str:
    """Hill 順 (C・H の後はアルファベット順)。CalcMolFormula と同じ (電荷の記号は付けない)。"""
    keys = (['C', 'H'] if c.get('C') else []) + sorted(k for k in c if (k not in ('C', 'H') or not c.get('C')))
    return ''.join(f'{k}{c[k] if c[k] > 1 else ""}' for k in keys if c[k] > 0)


def shift(f: str, mod: str, sign: int) -> str | None:
    """式 f に修飾 mod を sign (+1 付ける / −1 外す) した式。元素が負になれば None。"""
    c = fdict(f)
    for e, n in DELTA[mod].items():
        c[e] += sign * n
    if any(v < 0 for v in c.values()):
        return None
    return fstr(c)


def mol_counts(m) -> Counter:
    c = Counter()
    for a in m.GetAtoms():
        c[a.GetSymbol()] += 1
        c['H'] += a.GetTotalNumHs()
    return c


def prep(smiles: str):
    """stereo 除去 → Kekulé 形・H は暗黙。返り値 (mol, 元の芳香族 flag の list, 元素数 Counter)。失敗は (None, None, None)。"""
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None, None, None
    Chem.RemoveStereochemistry(m)
    c0 = mol_counts(m)
    arom = [a.GetIsAromatic() for a in m.GetAtoms()]
    k = Chem.RWMol(m)
    try:
        Chem.Kekulize(k, clearAromaticFlags=True)
    except Exception:
        return None, None, None
    for a in k.GetAtoms():
        if a.GetNumRadicalElectrons():
            return None, None, None
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
    try:
        Chem.SanitizeMol(k)
        Chem.Kekulize(k, clearAromaticFlags=True)
    except Exception:
        return None, None, None
    if mol_counts(k) != c0:
        return None, None, None
    return k.GetMol(), arom, c0


def _site_ok(atom, site: str, aromatic: bool) -> bool:
    if atom.GetFormalCharge() or atom.GetTotalNumHs() < 1:
        return False
    z = atom.GetSymbol()
    return ((site == 'OH' and z == 'O') or (site == 'NH' and z == 'N') or (site == 'SH' and z == 'S')
            or (site == 'CH' and z == 'C') or (site == 'arCH' and z == 'C' and aromatic))


def _canon_frag(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


_GROUPS = {}


def groups():
    """{基の canonical (結合点 * つき): [(mod, 部位)]} と {mod: [(基の mol, 結合点の隣の index)]}。"""
    if _GROUPS:
        return _GROUPS['canon'], _GROUPS['mols']
    canon, mols = {}, {}
    for mod, (_, gs, sites) in MODS.items():
        for g in gs:
            gm = Chem.MolFromSmiles(g)
            canon.setdefault(Chem.MolToSmiles(gm), []).append(mod)
            d = [a.GetIdx() for a in gm.GetAtoms() if a.GetAtomicNum() == 0][0]
            nb = gm.GetAtomWithIdx(d).GetNeighbors()[0].GetIdx()
            rw = Chem.RWMol(gm)
            rw.RemoveAtom(d)
            att = nb - (1 if nb > d else 0)
            gk = rw.GetMol()
            Chem.SanitizeMol(gk)
            mols.setdefault(mod, []).append((gk, att))
    _GROUPS['canon'], _GROUPS['mols'] = canon, mols
    return canon, mols


def _emit(rw, expect: Counter, out: dict, tag):
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return
    if len(Chem.GetMolFrags(rw)) != 1 or mol_counts(rw) != expect:
        return
    try:
        s = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(rw)))
    except Exception:
        return
    if s and s not in out:
        out[s] = tag


def neighbors_mod(base, arom, c0: Counter, mods=None, directions=(+1, -1)) -> dict:
    """1 手の修飾近傍 {canonical SMILES: (mod, sign, 部位原子 index)}。mods で型を絞れる。"""
    canon, gmols = groups()
    mods = list(MODS) if mods is None else list(mods)
    out = {}
    n = base.GetNumAtoms()
    atoms = list(base.GetAtoms())
    # 付ける
    if +1 in directions:
        for mod in mods:
            if mod == 'h2':
                continue
            exp = c0 + DELTA[mod]
            sites = MODS[mod][2]
            for a in atoms:
                i = a.GetIdx()
                if not any(_site_ok(a, s, arom[i]) for s in sites):
                    continue
                for gk, att in gmols[mod]:
                    rw = Chem.RWMol(Chem.CombineMols(base, gk))
                    rw.AddBond(i, n + att, SINGLE)
                    _emit(rw, exp, out, (mod, +1, i))
    # 外す (基の側の断片の canonical で照合)
    if -1 in directions:
        ring = base.GetRingInfo()
        rm = set(mods) - {'h2'}
        for b in base.GetBonds():
            if b.GetBondType() != SINGLE or ring.NumBondRings(b.GetIdx()):
                continue
            fm = Chem.FragmentOnBonds(base, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
            frags = Chem.GetMolFrags(fm, sanitizeFrags=False)
            if len(frags) != 2:
                continue
            for core_atom, grp_atom in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
                gside = [f for f in frags if grp_atom in f][0]
                if len(gside) - 1 > 13 or core_atom in gside:
                    continue
                gs = _canon_frag(Chem.MolFragmentToSmiles(fm, atomsToUse=list(gside)))
                hit = [m for m in canon.get(gs, []) if m in rm]
                if not hit:
                    continue
                drop = sorted(x for x in gside if x < n)
                rw = Chem.RWMol(base)
                rw.RemoveBond(core_atom, grp_atom)
                for x in reversed(drop):
                    rw.RemoveAtom(x)
                ci = core_atom - sum(1 for x in drop if x < core_atom)
                try:
                    Chem.SanitizeMol(rw)
                except Exception:
                    continue
                ca = rw.GetAtomWithIdx(ci)
                for mod in hit:
                    if any(_site_ok(ca, s, ca.GetIsAromatic()) for s in MODS[mod][2]):
                        _emit(Chem.RWMol(rw), c0 - DELTA[mod], out, (mod, -1, core_atom))
    # h2
    if 'h2' in mods:
        for b in base.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if atoms[i].GetSymbol() != 'C' or atoms[j].GetSymbol() != 'C' or arom[i] or arom[j]:
                continue
            if +1 in directions and b.GetBondType() == DOUBLE:
                rw = Chem.RWMol(base)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(SINGLE)
                _emit(rw, c0 + DELTA['h2'], out, ('h2', +1, i))
            if (-1 in directions and b.GetBondType() == SINGLE and atoms[i].GetTotalNumHs() >= 1
                    and atoms[j].GetTotalNumHs() >= 1 and not atoms[i].GetFormalCharge() and not atoms[j].GetFormalCharge()):
                rw = Chem.RWMol(base)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(DOUBLE)
                try:
                    Chem.SanitizeMol(rw)
                except Exception:
                    continue
                if rw.GetAtomWithIdx(i).GetIsAromatic() or rw.GetAtomWithIdx(j).GetIsAromatic():
                    continue  # 芳香族化すると逆向き (芳香族の水素化は表に無い) が無い → 可逆性のため捨てる
                _emit(rw, c0 - DELTA['h2'], out, ('h2', -1, i))
    try:
        self_s = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(base)))
        out.pop(self_s, None)
    except Exception:
        pass
    return out
