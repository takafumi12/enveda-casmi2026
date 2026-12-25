"""PROP-011 共通部品: ① チャネル間一致の特徴 6 本・panel 候補表の書き出し・自然被覆の rr。

① は公開 NB (rank_features の cross-channel agreement) の**考え方の再実装** (コードは写していない — R7・R9):
  mr      = FPNet (fp_ll_mean) の分子内正規化順位 (0 = 最良) = (fp_ll_mean_rk − 1) / max(1, n − 1)
  x_lv_mr = lib_max · (1 − mr)、x_ap_mr = ana_p3_max · (1 − mr)
  x_agree   = 1 − mr[library 最良候補] (lib_max の分子内最大が 0 なら 0)。argmax の同点は pidx の小さい方
  x_agree_a = 1 − mr[analog 最良候補] (ana_p3_max、同上)
  x_agree_lvmax = x_agree · lvmax
  x_corr  = corr(lib_max, −mr) (分子内。lib_max か mr が定数なら 0 — R6)
候補表の規則は scripts/p008_export_cands.py と同じ (identity 検査は p011_gate0.py)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P008 = ROOT / "data/processed/p008"
EXTR = {"t0": P008 / "own", "t101": P008 / "own_rs101", "t102": P008 / "own_rs102"}
XFEAT = ["x_lv_mr", "x_ap_mr", "x_agree", "x_agree_a", "x_agree_lvmax", "x_corr"]
NON_FEAT = {"qid", "unit", "pidx", "is_truth", "set", "fold", "mode"}


def add_xfeat(f: pd.DataFrame) -> pd.DataFrame:
    """特徴表 (qid × pidx) に ① の 6 列を足して返す (行順は qid, pidx に並べ替える)。"""
    f = f.sort_values(["qid", "pidx"]).reset_index(drop=True)
    g = f.groupby("qid", sort=False)
    n = g["pidx"].transform("size").to_numpy()
    rk = f["fp_ll_mean_rk"].to_numpy()
    assert np.nanmin(rk) >= 1 and (rk <= n).all() and not np.isnan(rk).any(), "fp_ll_mean_rk の範囲が不正"
    mr = (rk - 1) / np.maximum(1, n - 1)
    lv = f["lib_max"].to_numpy()
    ap = f["ana_p3_max"].to_numpy()
    f["_mr"] = mr
    lvmax = g["lib_max"].transform("max").to_numpy()
    apmax = g["ana_p3_max"].transform("max").to_numpy()

    def best_mr(col, vmax):
        # 分子内で col が最大の行 (同点は pidx 最小 = 並べ替え済みの先頭) の mr
        idx = f.groupby("qid", sort=False)[col].idxmax()
        m = pd.Series(mr[idx.to_numpy()], index=idx.index)
        out = f["qid"].map(m).to_numpy()
        return np.where(vmax > 0, 1.0 - out, 0.0)

    f["x_lv_mr"] = lv * (1 - mr)
    f["x_ap_mr"] = ap * (1 - mr)
    f["x_agree"] = best_mr("lib_max", lvmax)
    f["x_agree_a"] = best_mr("ana_p3_max", apmax)
    f["x_agree_lvmax"] = f["x_agree"] * lvmax
    # 分子内の相関 corr(lv, −mr)。どちらかの分散が 0 なら 0
    nm = -mr
    lm = g["lib_max"].transform("mean").to_numpy()
    f["_a"], f["_b"] = lv - lm, nm - pd.Series(nm).groupby(f["qid"]).transform("mean").to_numpy()
    f["_ab"], f["_aa"], f["_bb"] = f["_a"] * f["_b"], f["_a"] ** 2, f["_b"] ** 2
    s = f.groupby("qid", sort=False)[["_ab", "_aa", "_bb"]].transform("sum")
    den = np.sqrt(s["_aa"].to_numpy() * s["_bb"].to_numpy())
    ok = (s["_aa"].to_numpy() / n > 1e-18) & (s["_bb"].to_numpy() / n > 1e-18)
    f["x_corr"] = np.where(ok, s["_ab"].to_numpy() / np.where(ok, den, 1.0), 0.0)
    f = f.drop(columns=["_mr", "_a", "_b", "_ab", "_aa", "_bb"])
    for c in XFEAT:
        v = f[c].to_numpy()
        assert np.isfinite(v).all(), f"{c} に非有限値"
        assert np.nanstd(v) > 0, f"{c} が全行で定数 (配線切れ?)"
    return f


def wiring_report(f: pd.DataFrame, sets: pd.Series) -> dict:
    """R6 の配線検査: lvmax > 0 の分子の割合 (set 別)、agree の分散、corr = 0 の割合。"""
    u = f.groupby("qid").agg(lvmax=("lib_max", "max"), agree=("x_agree", "first"), corr=("x_corr", "first"))
    u["set"] = u.index.map(sets)
    out = {}
    for s, d in u.groupby("set"):
        out[s] = {"n_mol": int(len(d)), "frac_lvmax_pos": float((d["lvmax"] > 0).mean()),
                  "agree_std": float(d["agree"].std()), "frac_corr_zero": float((d["corr"] == 0).mean())}
    return out


class CandExporter:
    """scripts/p008_export_cands.py と同じ規則で (特徴表, score) → eval_panels の候補表。"""

    def __init__(self):
        pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet",
                               columns=["pidx", "key", "j_group"])
        g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                            columns=["metric_key", "fold", "group_id"])
        train = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
        self.key = pool["key"].to_numpy()
        self.src = np.where(pool["j_group"].to_numpy() >= 0, "forced",
                            np.where(pool["key"].isin(train).to_numpy(), "train_folds", "coconut_2026-10"))
        jc1 = pd.read_parquet(ROOT / "data/processed/splits/split_v2/jc1_reference.parquet", columns=["group_id"])
        self.jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
        self.q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")

    def export(self, f: pd.DataFrame, score: np.ndarray, panels: list[str]) -> pd.DataFrame:
        panel_q = self.q.loc[self.q["set"].isin(panels), "qid"]
        m = f["qid"].isin(panel_q).to_numpy()
        c = f.loc[m, ["qid", "pidx"]].assign(s=np.asarray(score)[m])
        c = c.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
        c["pos"] = c.groupby("qid").cumcount() + 1
        c["key"] = self.key[c["pidx"].to_numpy()]
        c["source"] = self.src[c["pidx"].to_numpy()]
        is_c1 = c["qid"].str.startswith("J-c1:").to_numpy() & (c["source"] == "forced").to_numpy() \
            & np.isin(c["key"].to_numpy(), list(self.jc1_keys))
        c.loc[is_c1, "source"] = "jc1_reference"
        empty = sorted(set(panel_q) - set(c["qid"]))
        ph = pd.DataFrame({"qid": empty, "pidx": -1, "s": np.nan, "pos": 0, "key": None, "source": "train_folds"})
        c = pd.concat([c, ph], ignore_index=True)
        return c[["qid", "key", "pos", "source"]].reset_index(drop=True)
