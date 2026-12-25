"""PROP-018 共通部品: 類縁の特徴を「現行 (ECFP4・上位 100 行・spectrum ごと)」「B_pub (6,930 bit Tanimoto)」「S_dedup
(1 構造 1 代表・上位 200 構造・分子で先に集約)」で作る。

現行の式は src/casmi/channels/features.py の unit_features の analog 部分と同じ (p1 = max T·s、p3 = max T·s³、
wm = Σ_top20 T·s³ / Σ s³、tm = max_top10 T、spectrum ごと → 分子で max / mean)。identity: 現行版を作り直して既存の
特徴表の ana_* と一致することを p018_gate0.py で assert する。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from casmi.fp import tanimoto_matrix

ROOT = Path(__file__).resolve().parent.parent
N_TOP_W, N_TOP_T = 20, 10
N_DEDUP = 200
ANA6 = ["ana_p1_max", "ana_p3_max", "ana_p3_mean", "ana_wmean_max", "ana_wmean_mean", "ana_tmax"]
ANA_REL = ["ana_p3_max_rk", "ana_p3_max_gap", "ana_wmean_max_rk", "ana_wmean_max_gap"]


class Pool:
    def __init__(self):
        self.ecfp = np.load(ROOT / "data/processed/candidate_db/pool_v1/fp.npy", mmap_mode="r")
        self.pub = np.load(ROOT / "data/processed/p008/p1/pool_v1_fp6930.npy", mmap_mode="r")
        pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
        self.pidx_of_key = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])


def load_neighbors(path: Path, pool: Pool) -> dict:
    """analog.parquet → {qid: DataFrame(row, a_pidx, sim)}。参照行 → 構造 key → pool の pidx (p002_features と同じ)。"""
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["normalized_smiles"])
    gk = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                         columns=["normalized_smiles", "metric_key"]).set_index("normalized_smiles")["metric_key"]
    row_key = gk.reindex(meta["normalized_smiles"]).to_numpy()
    a = pd.read_parquet(path)
    a["a_pidx"] = pool.pidx_of_key.reindex(row_key[a["ref_row"].to_numpy()]).to_numpy()
    assert a["a_pidx"].notna().all(), "analog の参照構造が pool に無い"
    a["a_pidx"] = a["a_pidx"].astype(np.int64)
    a["sim"] = np.maximum(a["cos"], a["cos_nl"])
    return {k: v[["row", "a_pidx", "sim"]] for k, v in a.groupby("qid")}


def _per_spectrum(C, fpa, a_rows: pd.DataFrame, rows: np.ndarray):
    """spectrum ごとの (p1, p3, wm, tm) [nc, ns]。現行の式。"""
    nc, ns = C.shape[0], len(rows)
    p1, p3, wm, tm = (np.zeros((nc, ns)) for _ in range(4))
    for j, r in enumerate(rows):
        a = a_rows[a_rows["row"] == r] if a_rows is not None else None
        if a is None or len(a) == 0:
            continue
        a = a.sort_values("sim", ascending=False)  # features.py と同じ並べ方 (同点の順も合わせる)
        s = a["sim"].to_numpy()
        T = tanimoto_matrix(C, fpa[a["a_pidx"].to_numpy()])
        p1[:, j] = (T * s).max(1)
        p3[:, j] = (T * s ** 3).max(1)
        w = s[:N_TOP_W] ** 3
        wm[:, j] = (T[:, :N_TOP_W] * w).sum(1) / max(w.sum(), 1e-9)
        tm[:, j] = T[:, :N_TOP_T].max(1)
    return p1, p3, wm, tm


def spectrum_features(pids, rows, a_rows, fp, prefix: str) -> dict:
    """現行の 6 特徴の式 (spectrum ごと → 分子)。fp = ECFP4 (現行) か 6,930 bit (B_pub)。"""
    C = fp[pids]
    p1, p3, wm, tm = _per_spectrum(C, fp, a_rows, rows)
    return {f"{prefix}p1_max": p1.max(1), f"{prefix}p3_max": p3.max(1), f"{prefix}p3_mean": p3.mean(1),
            f"{prefix}wmean_max": wm.max(1), f"{prefix}wmean_mean": wm.mean(1), f"{prefix}tmax": tm.max(1)}


def dedup_features(pids, a_rows, fp, prefix: str = "sd_") -> dict:
    """S_dedup: 分子内の全 spectrum の近傍を構造ごとの最大 sim の 1 行にまとめ、上位 200 構造で p1・p3・wm・tm。"""
    nc = len(pids)
    if a_rows is None or len(a_rows) == 0:
        z = np.zeros(nc)
        return {f"{prefix}p1": z, f"{prefix}p3": z, f"{prefix}wm": z, f"{prefix}tm": z}
    d = a_rows.groupby("a_pidx")["sim"].max().sort_values(ascending=False, kind="stable").iloc[:N_DEDUP]
    s = d.to_numpy()
    T = tanimoto_matrix(fp[pids], fp[d.index.to_numpy()])
    w = s[:N_TOP_W] ** 3
    return {f"{prefix}p1": (T * s).max(1), f"{prefix}p3": (T * s ** 3).max(1),
            f"{prefix}wm": (T[:, :N_TOP_W] * w).sum(1) / max(w.sum(), 1e-9), f"{prefix}tm": T[:, :N_TOP_T].max(1)}


def rel(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """分子内の順位 (降順 method=min) と最大との差 (features.py と同じ式)。df は 1 分子。"""
    v = df[col]
    df[col + "_rk"] = v.rank(ascending=False, method="min")
    df[col + "_gap"] = v - v.max()
    return df
