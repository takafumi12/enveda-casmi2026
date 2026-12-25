"""PROP-110 §7 の考察用の集計 (段階 ③)。分子ごとの表 e1_per_molecule.parquet (git 外) から集計だけを json に書く。

- 量 × 影響: Δe1 (δ − P) の下がった分子・上がった分子の数と 1 分子あたりの RR の差 (A 全体・CHNO・CHNO∧NP≥0)
- 順位の遷移: P で 1 位 → δ で 2 位 / 3 位以下 / δ で 1 位 ← P で 2 位以下
- pool の長さ (60 本で満たないか) × cos の層の Δe1 と repro − P (構成の交絡の確認)
- jnp の 2 panel と tims300 の pool が 60 本に満ちる割合 (test 型の近さの記述)
- (考察レビュー R7) δ で下がった分子のうち P で 1 位の分子: δ の 1 位が正解と同じ式 (異性体) か
- (考察レビュー B2) 測る版 δ (p102-b12、RR@25) の jnp_c1 の差を MM2-jnp と同じ 67 構造に限った値

usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p110_mech.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "data/processed/p110/e1_per_molecule.parquet").resolve()
OUT = ROOT / "experiments/evidence/p110-e1/mech.json"


def rank_of(rr: pd.Series) -> np.ndarray:
    return np.where(rr > 0, np.round(1.0 / rr.where(rr > 0, 1.0)), 999).astype(int)


def qe(s: pd.DataFrame) -> dict:
    d = s.rr60_delta - s.rr60_P
    dn, up = d < -1e-9, d > 1e-9
    rp, rd = rank_of(s.rr60_P), rank_of(s.rr60_delta)
    r = s.rr60_repro - s.rr60_P
    return {
        "n": int(len(s)), "mean": round(float(d.mean()), 4),
        "down_n": int(dn.sum()), "down_mean": round(float(d[dn].mean()), 4), "down_sum": round(float(d[dn].sum()), 2),
        "up_n": int(up.sum()), "up_mean": round(float(d[up].mean()), 4), "up_sum": round(float(d[up].sum()), 2),
        "P1_to_d2": int(((rp == 1) & (rd == 2)).sum()),
        "P1_to_d3plus": int(((rp == 1) & (rd >= 3) & (rd < 999)).sum()),
        "P1_to_dmiss": int(((rp == 1) & (rd == 999)).sum()),
        "d1_from_P2plus": int(((rd == 1) & (rp >= 2)).sum()),
        "repro_minus_P_down_n": int((r < -1e-9).sum()), "repro_minus_P_up_n": int((r > 1e-9).sum()),
    }


def main() -> None:
    d = pd.read_parquet(SRC)
    a = d[d.panel == "mm2a"].copy()
    assert len(a) == 1180, len(a)
    assert a.rr60_P.notna().all() and a.rr60_delta.notna().all() and a.rr60_repro.notna().all()
    assert (a.rr60_P > 0).mean() > 0.5
    chno = a[a.elem == "CHNO"]
    out = {"src": str(SRC.relative_to(ROOT.resolve()) if SRC.is_relative_to(ROOT.resolve()) else SRC.name),
           "qe": {"all": qe(a), "CHNO": qe(chno), "CHNO_np0": qe(chno[chno.np_score >= 0])}}
    a["pool_full60"] = a.len_P >= 60
    a["d"] = a.rr60_delta - a.rr60_P
    a["r"] = a.rr60_repro - a.rr60_P
    a["dr"] = a.rr60_delta - a.rr60_repro
    g = a.groupby(["cos_layer", "pool_full60"]).agg(n=("d", "size"), d=("d", "mean"), r=("r", "mean"), dr=("dr", "mean"))
    out["cos_x_pool"] = [{"cos_layer": k[0], "pool_full60": bool(k[1]), **{c: (int(v) if c == "n" else round(float(v), 4)) for c, v in row.items()}}
                         for k, row in g.iterrows()]
    g2 = a.groupby("pool_full60").agg(n=("d", "size"), d=("d", "mean"), r=("r", "mean"), dr=("dr", "mean"))
    out["pool"] = {str(bool(k)): {c: (int(v) if c == "n" else round(float(v), 4)) for c, v in row.items()} for k, row in g2.iterrows()}
    gc = a[a.elem == "CHNO"].groupby("pool_full60").agg(n=("d", "size"), d=("d", "mean"), r=("r", "mean"))
    out["pool_CHNO"] = {str(bool(k)): {c: (int(v) if c == "n" else round(float(v), 4)) for c, v in row.items()} for k, row in gc.iterrows()}
    out["pool_full60_share"] = {p: round(float((s.len_P >= 60).mean()), 3) for p, s in d.groupby("panel")}
    # R7: 異性体の入れ替わりか (BASE の forms、P で 1 位 = P の forms[0] が正解の式)
    import pickle
    def base(eng):
        f = (ROOT / f"data/processed/p110/e1/{eng}/mm2a/kroot/kaggle/working/p110_feats.pkl").resolve()
        B = pickle.load(open(f, "rb"))["BASE"]
        assert len(B) == 1180
        return B
    bP, bD = base("P"), base("delta")
    s = a[(a.rr60_P == 1.0) & (a.rr60_delta < 1.0)]
    same = [bD[m]["forms"][0] == bP[m]["forms"][0] for m in s.molecule_id]
    sc = s[s.elem == "CHNO"]
    same_c = [bD[m]["forms"][0] == bP[m]["forms"][0] for m in sc.molecule_id]
    out["r7_isomer"] = {"P1_delta_not1_n": int(len(s)), "delta_top1_same_formula": int(sum(same)),
                        "CHNO_n": int(len(sc)), "CHNO_same_formula": int(sum(same_c))}
    # B2: 測る版 δ の jnp_c1 の差を 67 構造に (b12 の e1_* は RR@25)
    b = pd.read_parquet((ROOT / "data/processed/p102/b12_paths.parquet").resolve())
    b = b[b.panel == "jnp_c1"].copy()
    b["k"] = b.mid.str.replace("jnp_", "", regex=False)
    ks = set(d[d.panel == "mm2jnp"].key)
    s67 = b[b.k.isin(ks)]
    assert len(b) == 250 and len(s67) == 67, (len(b), len(s67))
    out["b2_measured_delta_jnpc1"] = {
        nm: {"n": int(len(x)), "base": round(float(x.e1_base.mean()), 4), "own3d_nodv": round(float(x.e1_own3d_nodv.mean()), 4),
             "d_own_minus_base": round(float((x.e1_own3d_nodv - x.e1_base).mean()), 4),
             "d_repro_minus_base": round(float((x.e1_repro - x.e1_base).mean()), 4)}
        for nm, x in (("all250", b), ("same67", s67))}
    # m4: s_row の兄弟の塊単位の bootstrap (10,000、seed 20261028)
    rng = np.random.default_rng(20261028)
    out["s_row_ci"] = {}
    for nm, x in (("all", a), ("CHNO", a[a.elem == "CHNO"])):
        g = x.groupby("cluster").agg(r=("r", "sum"), d=("d", "sum"))
        R, D = g.r.to_numpy(), g.d.to_numpy()
        idx = rng.integers(0, len(g), size=(10000, len(g)))
        sr = R[idx].sum(1) / D[idx].sum(1)
        out["s_row_ci"][nm] = {"point": round(float(R.sum() / D.sum()), 3),
                               "ci": [round(float(np.quantile(sr, .025)), 3), round(float(np.quantile(sr, .975)), 3)]}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
