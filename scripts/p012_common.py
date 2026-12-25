"""PROP-012 共通部品: c1 分子の c2 版の特徴・A' (決定的設定 5 本) の採点・library 単独の順位。

c2 版の作り方 (library チャネルの再計算を省く根拠 — scripts/p002_spectral.py の参照規則):
  c1 の library 参照 = c2 の参照 (自 group 以外) + 自 group の別ライブラリの行。lib.parquet は key ごとの集計で、自 group の行は
  自 group の metric key にしか寄与しない (同じ metric key は union-find で同じ group)。よって c2 版 = c1 版から
  「自 group の metric key の候補」の lib_* 4 列を 0 にし、lib_max_rk・lib_max_gap を分子内で計算し直したもの。
  analog (自 group を常に除く)・FPNet・MetFrag は spectrum と候補が同じなので変わらない。
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LIB4 = ["lib_max", "lib_mean", "lib_same_max", "lib_nref"]
DET_MODELS = ROOT / "data/processed/ranker_det_v1/run1/models"
SEEDS = [0, 1, 2, 3, 4]


def lib_rank_gap(f: pd.DataFrame) -> pd.DataFrame:
    """lib_max_rk・lib_max_gap を分子内で (src/casmi/channels/features.py と同じ式: rank 降順 method=min、v − max)。"""
    g = f.groupby("qid", sort=False)["lib_max"]
    f["lib_max_rk"] = g.rank(ascending=False, method="min")
    f["lib_max_gap"] = f["lib_max"] - g.transform("max")
    return f


def own_group_pidx(qids: pd.Series, q: pd.DataFrame) -> dict:
    """qid → 自 group の metric key に当たる pool の pidx 集合。"""
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "metric_key"])
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
    pk = pool.groupby("key")["pidx"].apply(set)
    keys = g.groupby("group_id")["metric_key"].apply(set)
    out = {}
    for u in qids.unique():
        ks = keys.get(q.loc[u, "group_id"], set())
        out[u] = set().union(*[pk.get(k, set()) for k in ks]) if ks else set()
    return out


def c2_version(f: pd.DataFrame, q: pd.DataFrame, suffix: str = "~c2") -> pd.DataFrame:
    """c1 モードの特徴表 → 同じ分子の c2 版 (qid に suffix)。"""
    f = f.copy()
    own = own_group_pidx(f["qid"], q)
    hit = np.fromiter((p in own[u] for u, p in zip(f["qid"], f["pidx"])), bool, len(f))
    assert hit.any(), "自 group の候補が 1 行も無い (配線?)"
    f.loc[hit, LIB4] = 0.0
    f = lib_rank_gap(f)
    f["qid"] = f["qid"] + suffix
    f["unit"] = f["qid"]
    return f


def aprime_score(f: pd.DataFrame, models: Path = DET_MODELS, pattern: str = "A_s{s}.txt", seeds=SEEDS) -> np.ndarray:
    """A' の 5 本平均 (既定 = 決定的設定の run1、判定方式 v3)。"""
    bs = [lgb.Booster(model_file=str(models / pattern.format(s=s))) for s in seeds]
    cols = bs[0].feature_name()
    return np.mean([b.predict(f[cols], num_iteration=b.best_iteration) for b in bs], axis=0)


def truth_rank(f: pd.DataFrame, score: np.ndarray, qids) -> pd.Series:
    """score 降順・同点 pidx 昇順で正解 (is_truth) の順位 (無ければ 0)。"""
    d = f[["qid", "pidx", "is_truth"]].assign(s=score).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
    d["pos"] = d.groupby("qid").cumcount() + 1
    return d[d["is_truth"]].groupby("qid")["pos"].min().reindex(qids).fillna(0).astype(int)


def library_score(f: pd.DataFrame, a_score: np.ndarray) -> np.ndarray:
    """library 単独の順位を作る score: lib_max 降順、同点と lib_max = 0 は A' スコア順 (PROP-012 §2.1)。"""
    a = np.asarray(a_score, float)
    z = (a - a.min()) / max(a.max() - a.min(), 1e-12)   # [0, 1] に収め、lib_max の差 (≥ 1e-6 程度) より小さい重みで足す
    return f["lib_max"].to_numpy() + 1e-9 * z


def mol_obs(f: pd.DataFrame) -> pd.DataFrame:
    """分子単位の観測量 (§2.1 G0-2 で事前列挙)。lib 1 位 = lib_max 最大 (同点は pidx 最小)。"""
    f = f.sort_values(["qid", "pidx"]).reset_index(drop=True)
    i1 = f.groupby("qid")["lib_max"].idxmax()
    top = f.loc[i1].set_index("qid")
    second = f.drop(index=i1.to_numpy()).groupby("qid")["lib_max"].max()
    o = pd.DataFrame({"lvmax": top["lib_max"], "lib_gap12": top["lib_max"] - second.reindex(top.index).fillna(0),
                      "lib1_nref": top["lib_nref"], "lib1_same_max": top["lib_same_max"],
                      "lib1_fp_rk_norm": (top["fp_ll_mean_rk"] - 1) / np.maximum(top["n_cand"] - 1, 1),
                      "lib1_ana_p3": top["ana_p3_max"], "lib1_mf_mean": top["mf_mean"].fillna(0),  # MetFrag 未計算 (NaN) は 0
                      "log_n_cand": np.log(top["n_cand"])})
    o["y_lib1_truth"] = (top["is_truth"] & (top["lib_max"] > 0)).astype(int)
    t = f[f["is_truth"]].groupby("qid")["lib_max"].max()
    o["truth_ref_cos"] = t.reindex(o.index).fillna(0)
    return o


OBS = ["lvmax", "lib_gap12", "lib1_nref", "lib1_same_max", "lib1_fp_rk_norm", "lib1_ana_p3", "lib1_mf_mean", "log_n_cand"]
