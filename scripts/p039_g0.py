#!/usr/bin/env python3
"""PROP-039 gate 0 の読み: GeMS 照合 (scripts/p039_gems.py の gems_match.parquet) から panel ごとの一致率と §3 の判定を出す。

率 (分子単位): (i) 1 分子 1 spectrum (seed 0 で 1 本抽出) と (ii) いずれかの spectrum の 2 通り。
  偶然一致の床 = +5 Da 窓の率 (同じ数え方) を引く。水準 L1 (±0.005 Da・cos ≥ 0.99) / L2 (±0.01・≥ 0.95) / L2' (≥ 0.80)。
  質量帯 (正解の precursor < 300 / 300-500 / ≥ 500) で層別。
判定 (§3、事前固定): G0-stop = r1_np − max(r1_alt, r1_e180) ≥ 0.15 かつ J-alt で「L2 一致の分子の融合差 − 不一致の分子の融合差」
  (PROP-038 の Fs7D_d1s0_e2 − F、FP 単独) の 95% CI 下端 > 0。G0-shrink / G0-discount / G0-pass は §3 の表のとおり。
出力: experiments/evidence/p039-g0/gate0.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p039_g0.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402

E = ROOT / "experiments/evidence/p039-g0"
SETS = ["J-np", "J-alt", "J-e180"]
LV = {"L1": ("max_cos_005", 0.99), "L2": ("max_cos", 0.95), "L2p": ("max_cos", 0.80)}


def flags(d: pd.DataFrame, shift: bool) -> pd.DataFrame:
    out = {}
    for k, (c, th) in LV.items():
        col = "shift_max_cos" if shift else c  # 床は +5 Da 窓 (±0.01) の同じ閾値
        out[k] = d[col] >= th
    return pd.DataFrame(out, index=d.index)


def rates(d: pd.DataFrame) -> dict:
    """d = spectrum 行 (qid・set)。分子単位の率を (1 本抽出, いずれか) × (実, 床) で。"""
    one = d.groupby("qid").sample(1, random_state=0)
    res = {}
    for name, x in (("one", one), ("any", d)):
        f, fs = flags(x, False), flags(x, True)
        f["qid"], fs["qid"] = x["qid"].to_numpy(), x["qid"].to_numpy()
        m, ms = f.groupby("qid").any(), fs.groupby("qid").any()
        res[name] = {k: {"raw": round(float(m[k].mean()), 4), "floor": round(float(ms[k].mean()), 4),
                         "net": round(float(m[k].mean() - ms[k].mean()), 4)} for k in LV}
        res[name]["n_mol"] = int(len(m))
    return res


def main():
    g = pd.read_parquet(E / "gems_match.parquet")
    assert len(g) > 5000 and g["n_win"].sum() > 0
    j = g[g["set"].isin(SETS)].copy()
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    # 質量帯は分子の query precursor の中央値で
    pm = j.groupby("qid")["prec"].median()
    j["mbin"] = pd.cut(pm.reindex(j["qid"]).to_numpy(), [0, 300, 500, 2000], labels=["<300", "300-500", "≥500"]).astype(str)
    out = {"panels": {}, "ctrl": rates(g[g["set"] == "train-ctrl"].assign(qid=lambda x: x["row"].astype(str)))}
    for s in SETS:
        d = j[j["set"] == s]
        r = rates(d)
        r["by_mass"] = {b: rates(x)["one"] for b, x in d.groupby("mbin") if x["qid"].nunique() >= 10}
        r["max_cos_quantiles_spec"] = [round(float(v), 3) for v in d["max_cos"].quantile([.5, .9, .99, 1.0])]
        out["panels"][s] = r
        print(s, json.dumps(r["one"], ensure_ascii=False))
    # 一致した spectrum の出所 (MSV の dataset)
    hit = j[j["max_cos"] >= 0.95]
    out["hit_datasets"] = {s: hit[hit["set"] == s]["best_name"].str.split("_").str[0].value_counts().head(10).to_dict() for s in SETS}

    # 判定 (§3)
    r1 = {s: out["panels"][s]["one"]["L1"]["net"] for s in SETS}
    r2 = {s: out["panels"][s]["one"]["L2"]["net"] for s in SETS}
    d1 = r1["J-np"] - max(r1["J-alt"], r1["J-e180"])
    d2 = r2["J-np"] - max(r2["J-alt"], r2["J-e180"])
    pmol = pd.read_parquet(ROOT / "experiments/evidence/p038-g0/per_molecule.parquet").set_index("qid")
    fa = flags(j, False).assign(qid=j["qid"].to_numpy()).groupby("qid").any()
    ja = pmol[pmol["set"] == "J-alt"].copy()
    ja = ja[ja.index.isin(fa.index)]  # D を付けた分子
    ja["L2"] = fa["L2"].reindex(ja.index).astype(bool)
    ja["d"] = ja["Fs7D_d1s0_e2"] - ja["F"]
    a, b = ja.loc[ja["L2"], "d"].to_numpy(), ja.loc[~ja["L2"], "d"].to_numpy()
    rng = np.random.default_rng(0)
    if len(a) >= 5:
        bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
        lay = {"n_match": int(len(a)), "n_nomatch": int(len(b)), "d_match": round(float(a.mean()), 4),
               "d_nomatch": round(float(b.mean()), 4), "diff": round(float(a.mean() - b.mean()), 4),
               "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]}
    else:
        lay = {"n_match": int(len(a)), "n_nomatch": int(len(b)), "note": "一致が 5 分子未満で層の差を出さない (CI 下端 > 0 は不成立扱い)"}
    # 記録: J-np の一致/不一致別 (判定に使わない)
    jn = pmol[pmol["set"] == "J-np"]
    jn = jn[jn.index.isin(fa.index)]
    m = fa["L2"].reindex(jn.index).astype(bool)
    dn = jn["Fs7D_d1s0_e2"] - jn["F"]
    rec_np = {"n_match": int(m.sum()), "d_match": round(float(dn[m].mean()), 4) if m.any() else None,
              "d_nomatch": round(float(dn[~m].mean()), 4)}
    stop_a = d1 >= 0.15
    stop_b = lay.get("ci", [-1, -1])[0] > 0
    verdict = ("G0-stop" if stop_a and stop_b else "G0-shrink" if stop_a else "G0-discount" if d2 >= 0.15 else "G0-pass")
    out["gate"] = {"r1_net_one": r1, "r2_net_one": r2, "d1": round(d1, 4), "d2": round(d2, 4),
                   "jalt_match_layer": lay, "jnp_match_layer_record_only": rec_np, "verdict": verdict}
    (E / "gate0.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out["gate"], ensure_ascii=False, indent=1))
    print("出所", json.dumps(out["hit_datasets"], ensure_ascii=False))



def l2p_layers():
    """記録のみ (判定に使わない): L2' (cos ≥ 0.80) の一致の有無で分けた融合差 (Fs7D − F) と D 単独差 (D − Fs7)、J-alt と J-np。"""
    g = pd.read_parquet(E / "gems_match.parquet")
    j = g[g["set"].isin(SETS)]
    m = (j.assign(h=j["max_cos"] >= 0.80).groupby("qid")["h"].any())
    pm = pd.read_parquet(ROOT / "experiments/evidence/p038-g0/per_molecule.parquet").set_index("qid")
    out = {}
    for s in ("J-alt", "J-np"):
        x = pm[(pm["set"] == s) & pm.index.isin(m.index)].copy()
        x["h"] = m.reindex(x.index).astype(bool)
        out[s] = {str(k): {"n": int(len(v)), "d_fus": round(float((v["Fs7D_d1s0_e2"] - v["F"]).mean()), 4),
                           "d_D": round(float((v["Dalone_d1s0_e2"] - v["Fs7"]).mean()), 4)} for k, v in x.groupby("h")}
    r = json.loads((E / "gate0.json").read_text())
    r["record_l2p_layers"] = out
    (E / "gate0.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print("L2' の層 (記録のみ)", json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
    l2p_layers()
