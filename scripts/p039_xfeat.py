#!/usr/bin/env python3
"""PROP-039 X_diff・X_conf (ユーザー案、ledger p039-g1b-prereg): F (FPNet) と D (DreaMS) の食い違い・D の信頼度の特徴を足した表。

入力: X (または X_perm) の結合表 (scripts/p039_join.py --mode add の出力) と、d_bitdis 列つきの dfeat (p039_dfeat.py --bitdis)。
X_diff の追加列 (候補ごと):
  rank_diff   = (fp_ll_mean_rk − dfp_ll_mean_rk) / n_cand
  score_diff  = 分子内で標準化した dfp_ll_mean − 同 fp_ll_mean (sd 0 は 0)
  top5_rescue = dfp_ll_mean_rk ≤ 5 かつ fp_ll_mean_rk > 5 (K=5 は事前固定)
X_conf = X_diff + (分子単位の定数):
  d_margin (dfp_ll_mean の 1 位 − 2 位)・d_spread (dfp_ll_mean の分子内 sd)・fd_spearman (fp_ll_mean と dfp_ll_mean の分子内 Spearman)・
  d_bitdis・q_npeaks (num_peaks の分子平均)・q_prec (precursor_mz の分子中央値)
D の無い分子は D 由来の列が NaN (q_npeaks・q_prec は全分子)。
出力: <out>/X_diff[_perm]/features_molecule.parquet と <out>/X_conf[_perm]/... (p011_rank.py --feat-root の形)

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p039_xfeat.py --x data/processed/p039/feat/X \
      --dfeat data/processed/p039/dfeat_Xb_t0.parquet --qdir data/processed/p002 --out data/processed/p039/feat --suffix ""
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIFF = ["rank_diff", "score_diff", "top5_rescue"]
CONF = ["d_margin", "d_spread", "fd_spearman", "d_bitdis", "q_npeaks", "q_prec"]


def zs(g: pd.Series) -> pd.Series:
    sd = g.std(ddof=0)
    return (g - g.mean()) / sd if sd > 0 else g * 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--dfeat", required=True)
    ap.add_argument("--qdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name-diff", required=True, help="例 X_diff / X_diff_perm (抽出の接尾辞込み: X_diff_rs101)")
    ap.add_argument("--name-conf", required=True)
    a = ap.parse_args()
    f = pd.read_parquet(Path(a.x) / "features_molecule.parquet").sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
    d = pd.read_parquet(a.dfeat).sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
    assert len(f) == len(d) and (f[["qid", "unit", "pidx"]].values == d[["qid", "unit", "pidx"]].values).all()
    assert np.allclose(f["dfp_ll_mean"].to_numpy(), d["dfp_ll_mean"].to_numpy(), equal_nan=True), "dfeat と X の dfp が違う (perm の取り違え?)"
    hasd = f["dfp_ll_mean"].notna()
    f["rank_diff"] = (f["fp_ll_mean_rk"] - f["dfp_ll_mean_rk"]) / f["n_cand"]
    g = f.groupby("qid")
    f["score_diff"] = g["dfp_ll_mean"].transform(zs) - g["fp_ll_mean"].transform(zs)
    f["top5_rescue"] = ((f["dfp_ll_mean_rk"] <= 5) & (f["fp_ll_mean_rk"] > 5)).astype(float).where(hasd)
    diff = f.copy()
    # 分子単位の定数
    def mol(x: pd.DataFrame) -> pd.Series:
        v = x["dfp_ll_mean"].to_numpy()
        if np.isnan(v).all():
            return pd.Series({"d_margin": np.nan, "d_spread": np.nan, "fd_spearman": np.nan})
        s = np.sort(v)[::-1]
        sp = pd.Series(x["fp_ll_mean"].to_numpy()).corr(pd.Series(v), method="spearman") if len(v) > 2 else np.nan
        return pd.Series({"d_margin": s[0] - s[1] if len(s) > 1 else np.nan, "d_spread": v.std(), "fd_spearman": sp})
    m = f.groupby("qid")[["fp_ll_mean", "dfp_ll_mean"]].apply(mol)
    qs = pd.read_parquet(Path(a.qdir) / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "num_peaks", "precursor_mz"]).set_index("row")
    qs = qs.join(meta, on="row")
    assert qs["num_peaks"].notna().all()
    qm = qs.groupby("qid").agg(q_npeaks=("num_peaks", "mean"), q_prec=("precursor_mz", "median"))
    conf = diff.join(m, on="qid").join(qm, on="qid")
    conf["d_bitdis"] = d["d_bitdis"].to_numpy()
    assert conf["q_prec"].notna().all() and conf.loc[hasd, "d_bitdis"].notna().all()
    for name, t, cols in ((a.name_diff, diff, DIFF), (a.name_conf, conf, DIFF + CONF)):
        o = Path(a.out) / name
        o.mkdir(parents=True, exist_ok=True)
        t.to_parquet(o / "features_molecule.parquet", index=False)
        print(f"DONE {o} {t.shape} 非 NaN: " + ", ".join(f"{c} {t[c].notna().mean():.2f}" for c in cols))


if __name__ == "__main__":
    main()
