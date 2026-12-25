"""候補 pool と質量窓 (PROP-002 §2.2)。

pool = 構造の表 (metric_key 一意)。列: key / smiles (提出用、stereo 除去済み) / formula / mass (中性単同位体) / group_id。
**由来 (train か COCONUT か) の列は pool に持たせない** — 特徴に漏れると答えになる (survey §4)。
由来が要る診断 (被覆率) は `membership` を別に引く。

質量窓: spectrum ごとに 中性質量 M = precursor_mz − shift(adduct)、±ppm の窓を分子内で和集合にする。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data" / "processed" / "splits" / "split_v2"

PROTON, ELECTRON = 1.007276467, 0.000548580
H2O = 18.010564684
# m/z = M + shift (1 価)。test の 10 種 (meta.json query_rule.adducts) と同じ
ADDUCT_SHIFT = {
    "[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O, "[M+Na]+": 22.989769 - ELECTRON, "[M+K]+": 38.963707 - ELECTRON,
    "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - H2O, "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.968853 + ELECTRON,
}
WINDOW_PPM = 10.0


H_ATOM = 1.00782503207


def neutral_equiv_mass(exact_mol_wt, charge):
    """電荷の残る構造 → 中性換算の単同位体質量 (= ExactMolWt − 電荷 × H 原子)。

    InChIKey14 は protonation を区別しないので、flavylium 陽イオンや 4 級アンモニウムの label は中性形と同じ key になる。
    query 側は precursor − adduct shift = 中性形の質量なので、候補・正解の質量もこの換算で揃える (天井表で実測した窓外の原因)。
    """
    return np.asarray(exact_mol_wt, float) - np.asarray(charge, float) * H_ATOM


def dedupe_prefer_neutral(df: pd.DataFrame) -> pd.DataFrame:
    """候補表 (key / charge 列) を key で一意化。電荷 0 の表記を優先し、同順位は元の行順。

    規則 (PROP-002 天井表で実測): COCONUT の荷電種 (flavylium 陽イオン等) は中性形と同じ metric_key を持つので、
    先勝ちで荷電種が残ると質量が +1.008 ずれて正解が窓外に落ちる。→ 質量は中性換算、重複は電荷 0 優先。
    """
    o = np.argsort(np.abs(df["charge"].to_numpy()), kind="stable")
    return df.iloc[o].drop_duplicates("key", keep="first")


def neutral_mass(precursor_mz: np.ndarray, adducts) -> np.ndarray:
    """未知 adduct は NaN (黙って [M+H]+ にしない)。"""
    shift = np.array([ADDUCT_SHIFT.get(a, np.nan) for a in adducts], dtype=float)
    return np.asarray(precursor_mz, dtype=float) - shift


def load_split():
    """split_v2 の表と excluded_rows を読む。"""
    g = pd.read_parquet(SPLIT_DIR / "groups.parquet")
    rows = pd.read_parquet(SPLIT_DIR / "rows.parquet")
    ex = pd.read_parquet(SPLIT_DIR / "excluded_rows.parquet")
    return g, rows, ex


def train_structures(folds=("0", "1", "2", "3", "4")) -> pd.DataFrame:
    """指定 fold の構造 (excluded_rows だけにしか現れない group は除く)。metric_key で一意化。"""
    g, rows, ex = load_split()
    live = set(rows.loc[~rows["row"].isin(ex["row"]) & rows["fold"].isin(list(folds)), "group_id"])
    s = g[g["fold"].isin(list(folds)) & g["group_id"].isin(live)]
    return structures_from_groups(s)


def structures_from_groups(s: pd.DataFrame) -> pd.DataFrame:
    from casmi.metric import strip_stereo_smiles

    out = pd.DataFrame({
        "key": s["metric_key"].astype(str).to_numpy(),
        "smiles": [strip_stereo_smiles(x) for x in s["normalized_smiles"]],
        "formula": s["formula_rdkit"].astype(str).to_numpy(),
        "mass": neutral_equiv_mass(s["mono_mass"].to_numpy(float), s["net_charge"].to_numpy()),
        "group_id": s["group_id"].to_numpy(np.int64),
    })
    assert out["smiles"].notna().all() and out["key"].ne("nan").all()
    return out.drop_duplicates("key", keep="first").reset_index(drop=True)


def merge_pools(*parts: pd.DataFrame) -> pd.DataFrame:
    """先に来た表を優先して key で一意化し、質量順に並べる。"""
    p = pd.concat(parts, ignore_index=True).drop_duplicates("key", keep="first")
    p = p[np.isfinite(p["mass"])].sort_values("mass", kind="stable").reset_index(drop=True)
    assert len(p) > 0
    return p


class MassIndex:
    """質量順 pool への ±ppm 窓の検索。"""

    def __init__(self, pool: pd.DataFrame):
        assert pool["mass"].is_monotonic_increasing
        self.pool = pool
        self.mass = pool["mass"].to_numpy(float)

    def window(self, masses: np.ndarray, ppm: float = WINDOW_PPM) -> np.ndarray:
        """中性質量の配列 (分子内の spectrum) → 窓の和集合の pool 行番号 (昇順・一意)。"""
        m = np.asarray(masses, float)
        m = m[np.isfinite(m)]
        if len(m) == 0:
            return np.zeros(0, np.int64)
        lo = np.searchsorted(self.mass, m * (1 - ppm * 1e-6), "left")
        hi = np.searchsorted(self.mass, m * (1 + ppm * 1e-6), "right")
        return np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])).astype(np.int64)


def truth_keyset(truth_smiles: str) -> frozenset:
    """solution と同じ扱い: `,` 区切りの複数正解 → metric_key の集合。空なら例外。"""
    from casmi.metric import metric_key

    ks = frozenset(k for k in (metric_key(x) for x in truth_smiles.split(",") if x) if k)
    assert ks, f"正解 SMILES が parse できない: {truth_smiles!r}"
    return ks


def panel_queries() -> pd.DataFrame:
    """panel の各 spectrum に precursor_mz / adduct / 中性質量を付けた表。

    molecule_id は panel をまたいで共有される (J-c1 は J-np / J-e180 と同じ query) ので panel 列は持たない。
    panel への絞り込みは panels.parquet の (panel, molecule_id) で行う。"""
    ps = pd.read_parquet(SPLIT_DIR / "panel_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data" / "processed" / "train_meta.parquet",
                           columns=["row", "precursor_mz", "adduct", "ionization_mode", "ingest_lib"])
    q = ps.merge(meta, on="row", how="left", validate="many_to_one")
    assert q["precursor_mz"].notna().all(), "panel spectrum の meta が欠落"
    q["neutral_mass"] = neutral_mass(q["precursor_mz"].to_numpy(), q["adduct"])
    assert q["neutral_mass"].notna().all(), "panel に未知 adduct"
    return q
