"""MetFrag-lite チャネル: 候補構造を 1-2 結合で切った断片 (±2H) で説明できる peak 強度の割合。

断片質量は構造ごとに 1 回だけ計算してキャッシュ (key → 中性断片質量の昇順配列)。
照合は ion 質量 = 断片 + k·H (k = −2..+2) ± proton、許容 max(10 ppm, 0.003 Da)。
precursor ±0.5 Da の peak は分母・分子から外す (前駆体そのものは全候補で説明されるので情報が無い)。
"""
from __future__ import annotations

import numpy as np

H = 1.00782503207
PROTON = 1.007276467
PPM, ABS_TOL = 10.0, 0.003
MAX_BONDS_PAIR = 60       # 結合数がこれを超える構造は 1 結合切断のみ (計算量の上限)
PREC_EXCL = 0.5


def fragment_masses(smiles: str) -> np.ndarray:
    """中性断片 (重原子部分集合 + その H) の単同位体質量の一意昇順配列。分子全体を含む。"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(0)
    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = len(bonds)
    masses = {round(float(am.sum()), 5)}

    def comps(skip):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (u, v) in enumerate(bonds):
            if k in skip:
                continue
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        roots = np.array([find(i) for i in range(n)])
        return roots

    for i in range(nb):
        r = comps({i})
        for root in np.unique(r):
            masses.add(round(float(am[r == root].sum()), 5))
    # 2 結合切断: 新しい断片が出るのは (非環, 非環) と (同じ環系の環結合, 環結合) の組だけ
    # (環結合 1 本は単独では切れないので、非環との組は 1 結合切断と同じ断片になる)
    ri = mol.GetRingInfo()
    in_ring = [ri.NumBondRings(k) > 0 for k in range(nb)]
    sys_of = _ring_systems(mol, ri) if any(in_ring) else {}
    if nb <= MAX_BONDS_PAIR:
        for i in range(nb):
            for j in range(i + 1, nb):
                if in_ring[i] != in_ring[j]:
                    continue
                if in_ring[i] and sys_of.get(i) != sys_of.get(j):
                    continue
                r = comps({i, j})
                u = np.unique(r)
                if len(u) == 1:
                    continue
                for root in u:
                    masses.add(round(float(am[r == root].sum()), 5))
    return np.array(sorted(masses))


def _ring_systems(mol, ri) -> dict[int, int]:
    """環結合 → 環系 id (結合を共有する環を連結)。"""
    rings = [set(r) for r in ri.BondRings()]
    sid = list(range(len(rings)))
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            if rings[a] & rings[b] or _share_atom(mol, rings[a], rings[b]):
                old, new = sid[b], sid[a]
                sid = [new if x == old else x for x in sid]
    out = {}
    for k, r in enumerate(rings):
        for bidx in r:
            out[bidx] = sid[k]
    return out


def _share_atom(mol, ra, rb) -> bool:
    atoms = lambda r: {a for b in r for a in (mol.GetBondWithIdx(b).GetBeginAtomIdx(),  # noqa: E731
                                              mol.GetBondWithIdx(b).GetEndAtomIdx())}
    return bool(atoms(ra) & atoms(rb))


def ion_masses(frag: np.ndarray, positive: bool) -> np.ndarray:
    ks = np.arange(-2, 3) * H
    ion = (frag[:, None] + ks[None, :]).ravel() + (PROTON if positive else -PROTON)
    return np.sort(ion)


def explained(mz: np.ndarray, it: np.ndarray, precursor_mz: float, ions: np.ndarray) -> tuple[float, int]:
    """(説明された強度の割合, 説明された peak 数)。対象 peak 0 なら (nan, 0)。"""
    keep = np.abs(mz - precursor_mz) > PREC_EXCL
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or len(ions) == 0:
        return float("nan"), 0
    tol = np.maximum(mz * PPM * 1e-6, ABS_TOL)
    j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
    d = np.minimum(np.abs(ions[j] - mz), np.abs(ions[j - 1] - mz))
    hit = d <= tol
    return float(it[hit].sum() / it.sum()), int(hit.sum())
