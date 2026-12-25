"""PubChem 質量索引 (PROP-006 §2.1)。構築 (scripts/p006_build_pubchem.py) と窓の検索・遅延 key で同じ規則を使う。

索引の規則 (1 SMILES ごと):
  標準化 (`casmi.metric.standardize_candidate` と同じ: 多成分なら最大 fragment → 電荷があれば中和) → stereo 除去 →
  元素 ⊆ CHNOPS + F/Cl/Br/I・同位体ラベルなし → 中性換算質量 (ExactMolWt − 電荷 × H、`casmi.pool` と同じ) が 150-1,250 Da。
  stereo 除去後の SMILES が同じ行は 1 行にまとめる (最小 CID を残す)。**metric key は索引に持たない** —
  窓内の候補にだけ遅延計算し、key の重複除去は電荷 0 優先 (`casmi.pool.dedupe_prefer_neutral` と同じ規則)。
重原子組成のハッシュ (`hform`) は「同じ metric key ⇒ 同じ重原子組成」を使った前選別 (key 計算の数を減らす) にだけ使う。

保存形式 (data/processed/pubchem_idx/、質量昇順):
  mass.npy float64 / off.npy int64 (n+1) / smiles.npy uint8 (連結) / cid.npy int64 / charge.npy int8 / hform.npy int64
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ALLOWED = frozenset({"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
MASS_RANGE = (150.0, 1250.0)
H_ATOM = 1.00782503207
ROOT = Path(__file__).resolve().parents[2]
IDX_DIR = ROOT / "data" / "processed" / "pubchem_idx"

# 除外理由 (R7 の集計と構築の統計で同じ語彙)
OK, PARSE, ELEM, ISOTOPE, MASS = "ok", "parse_or_std_fail", "element", "isotope", "mass_range"


def heavy_formula(mol) -> str:
    from collections import Counter

    c = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    return "".join(f"{k}{c[k]}" for k in sorted(c))


def skeleton(smiles: str) -> str | None:
    """重原子の結合グラフ (元素つき、結合次数・芳香族・電荷・H を捨てる) の canonical SMILES。

    metric key が等しい ⇒ InChI の主層 (式・結合グラフ) が等しい ⇒ この骨格が等しい (tautomer・protonation は H と
    結合次数しか動かさない)。key の照合の**必要条件**として前選別に使う (key そのものの代わりにはしない)。"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    # stereo (原子の chiral tag・二重結合の E/Z) は metric key で除かれるのに canonical SMILES には残り、同じ骨格が
    # 別の文字列になっていた (2026-10-20 info-preproc-window: E180 の 43 分子を窓外と数え落とした)。最初に除く
    Chem.RemoveStereochemistry(mol)
    rw = Chem.RWMol(mol)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetNumRadicalElectrons(0)
    # 書き換えた RWMol をそのまま書くと、元の環・芳香族の情報が canonical の順位付けに残り、同じグラフでも
    # 別の文字列になることがある (PROP-010 で同じ key・別の骨格文字列の 5 分子を検出)。読み直して canonical にする
    m2 = Chem.MolFromSmiles(Chem.MolToSmiles(rw, canonical=True), sanitize=False)
    return Chem.MolToSmiles(m2, canonical=True) if m2 is not None else None


def hform_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little", signed=True)


def process_smiles(smi: str):
    """SMILES → (理由, 提出用 SMILES, 中性換算質量, 電荷, hform)。理由 ≠ ok なら他は None。

    標準化は standardize_candidate と同じ結果になる短絡: 単一成分なら最大 fragment 選択は恒等、電荷が無ければ中和は恒等。
    """
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi.metric import _LFC, _UNCHARGER

    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None:
        return PARSE, None, None, None, None
    try:
        if "." in smi:
            mol = _LFC.choose(mol)
        if any(a.GetFormalCharge() for a in mol.GetAtoms()):
            mol = _UNCHARGER.uncharge(mol)
        # standardize_candidate は MolToSmiles → 再 parse を経るので、同じ経路で揃える
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
        if mol is None:
            return PARSE, None, None, None, None
        Chem.RemoveStereochemistry(mol)
        ss = Chem.MolToSmiles(mol)
    except (ValueError, RuntimeError):
        return PARSE, None, None, None, None
    syms = {a.GetSymbol() for a in mol.GetAtoms()}
    if not syms <= ALLOWED:
        return ELEM, None, None, None, None
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        return ISOTOPE, None, None, None, None
    q = Chem.GetFormalCharge(mol)
    m = ExactMolWt(mol) - q * H_ATOM
    if not (MASS_RANGE[0] <= m <= MASS_RANGE[1]):
        return MASS, None, None, None, None
    return OK, ss, m, q, hform_hash(heavy_formula(mol))


class PubChemIndex:
    """質量昇順の mmap 索引。窓 → 行番号、行番号 → SMILES / CID / 電荷 / hform。"""

    def __init__(self, d: Path | str = IDX_DIR):
        d = Path(d)
        assert (d / "DONE").exists(), f"PubChem 索引が未完成: {d}"
        self.mass = np.load(d / "mass.npy", mmap_mode="r")
        self.off = np.load(d / "off.npy", mmap_mode="r")
        self.smi = np.load(d / "smiles.npy", mmap_mode="r")
        self.cid = np.load(d / "cid.npy", mmap_mode="r")
        self.charge = np.load(d / "charge.npy", mmap_mode="r")
        self.hform = np.load(d / "hform.npy", mmap_mode="r")
        import os
        assert len(self.mass) > int(os.environ.get("P006_MIN_ROWS", 1_000_000)), f"索引が小さすぎる ({len(self.mass)})"
        assert len(self.off) == len(self.mass) + 1

    def __len__(self):
        return len(self.mass)

    def window(self, masses, ppm: float = 10.0) -> np.ndarray:
        """中性質量の配列 (分子内の spectrum) → 窓の和集合の行番号 (昇順・一意)。casmi.pool.MassIndex と同じ規則。"""
        m = np.asarray(masses, float)
        m = m[np.isfinite(m)]
        if len(m) == 0:
            return np.zeros(0, np.int64)
        lo = np.searchsorted(self.mass, m * (1 - ppm * 1e-6), "left")
        hi = np.searchsorted(self.mass, m * (1 + ppm * 1e-6), "right")
        return np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])).astype(np.int64)

    def smiles(self, rows) -> list[str]:
        off = self.off
        return [bytes(self.smi[off[i]:off[i + 1]]).decode() for i in rows]
