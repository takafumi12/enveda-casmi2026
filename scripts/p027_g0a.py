#!/usr/bin/env python3
"""PROP-027 gate 0-a: A'v3 × 相方 P の RRF 融合を、identity (A'v3 × A'v3') の RRF を引いた超過で読む (既存の OOF 候補表だけ)。

融合の規則 (PROP-027 §2 で固定): 両 list を上位 40 で切り、metric key ごとに s = 1/(3 + r_self) + w/(3 + r_partner)
(片方にしか無い key はその片方の項だけ)、s の降順 (同点は自前の順)。上位 25 の採点だけが意味を持つので、
融合した上位の後ろに自前 list の残りを自前の順で付ける (被覆を自前と同じに保つため。MRR@25 は変わらない)。

list (いずれも 抽出 t0/t101/t102):
  A'v3  = ranker_det_v1/run1 seed 0-4 の score 平均 (bag_cands と同じ CandExporter)
  A'v3' = ranker_floor_v3 seed 5-9 の score 平均
  B12   = p011/B12_cands seed 0-4 の score 平均 (主の相方)
  A, A'' = score が残っていないので seed 0-4 の順位の平均 (Borda、同点は seed 0 の順) — 記録のみ

出力: data/processed/p027/g0a/<list>/<抽出>/cands_s0.parquet と <evidence>/g0a.json (分子ごとの順位は per_molecule.parquet)。
採点は eval_panels.py と同じ関数 (ranks_from_candidates / panel_metrics) を通す。主の数字は eval_panels CLI でも出して突合する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_panels import NAT_PANELS, baseline_sources  # noqa: E402
from casmi.evalv2 import boot_ci, coverage_keys, panel_metrics, ranks_from_candidates  # noqa: E402
from p011_common import CandExporter  # noqa: E402

EXTR = {"t0": ["J-np", "J-alt", "J-c1", "J-e180"], "t101": ["J-alt"], "t102": ["J-alt"]}
OUT = ROOT / "data/processed/p027/g0a"
EVID = ROOT / "experiments/evidence/p027-g0a"
TOP, K0 = 40, 3
WS = (0.6, 1.0)


def bag_scores(d: Path, e: str, seeds, ex: CandExporter) -> pd.DataFrame:
    xs = [pd.read_parquet(d / e / f"scores_s{s}.parquet") for s in seeds]
    base = xs[0][["qid", "pidx"]]
    for x in xs[1:]:
        assert (x["qid"].to_numpy() == base["qid"].to_numpy()).all() and (x["pidx"].to_numpy() == base["pidx"].to_numpy()).all()
    return ex.export(base, np.mean([x["s"].to_numpy() for x in xs], axis=0), EXTR[e])


def bag_ranks(d: Path, e: str, seeds) -> pd.DataFrame:
    xs = [pd.read_parquet(d / e / f"cands_s{s}.parquet") for s in seeds]
    c0 = xs[0]
    m = c0[["qid", "key", "source"]].copy()
    m["p0"] = c0["pos"].to_numpy()
    real = m["pos_ok"] = c0["pos"].to_numpy() > 0
    acc = []
    for x in xs:
        acc.append(m[["qid", "key"]].merge(x[["qid", "key", "pos"]], on=["qid", "key"], how="left", validate="1:1")["pos"].to_numpy())
    a = np.vstack(acc).astype(float)
    assert not np.isnan(a[:, real]).any(), "seed 間で候補集合が違う"
    m["mpos"] = a.mean(axis=0)
    emp = m[~real]
    m = m[real].sort_values(["qid", "mpos", "p0"])
    m["pos"] = m.groupby("qid").cumcount() + 1
    out = pd.concat([m, emp.assign(pos=0)], ignore_index=True)
    return out[["qid", "key", "pos", "source"]]


def fuse(cs: pd.DataFrame, cp: pd.DataFrame, w: float) -> pd.DataFrame:
    """自前 cs × 相方 cp。key は casmi.metric の key (pool の key 列)。"""
    for c in (cs, cp):
        r = c[c["pos"] > 0]
        assert not r.duplicated(["qid", "key"]).any(), "list 内で metric key が重複"
    s = cs[cs["pos"] > 0]
    p = cp[cp["pos"] > 0]
    st = s[s["pos"] <= TOP][["qid", "key", "pos", "source"]].rename(columns={"pos": "rs"})
    pt = p[p["pos"] <= TOP][["qid", "key", "pos", "source"]].rename(columns={"pos": "rp", "source": "src_p"})
    f = st.merge(pt, on=["qid", "key"], how="outer")
    f["source"] = f["source"].fillna(f["src_p"])
    f["s"] = np.where(f["rs"].notna(), 1.0 / (K0 + f["rs"]), 0.0) + np.where(f["rp"].notna(), w / (K0 + f["rp"]), 0.0)
    f = f.sort_values(["qid", "s", "rs", "rp", "key"], ascending=[True, False, True, True, True], na_position="last")
    f["pos"] = f.groupby("qid").cumcount() + 1
    n_top = f.groupby("qid")["pos"].max()
    rest = s[~s.set_index(["qid", "key"]).index.isin(f.set_index(["qid", "key"]).index)].copy()
    rest = rest.sort_values(["qid", "pos"])
    rest["pos"] = rest.groupby("qid").cumcount() + 1 + rest["qid"].map(n_top).fillna(0).astype(int).to_numpy()
    emp = cs[cs["pos"] == 0]
    out = pd.concat([f[["qid", "key", "pos", "source"]], rest[["qid", "key", "pos", "source"]], emp], ignore_index=True)
    assert len(out) == len(cs) and out["qid"].nunique() == cs["qid"].nunique()
    return out.sort_values(["qid", "pos"]).reset_index(drop=True)


def main():
    ex = CandExporter()
    P = ROOT / "data/processed"
    lists = {e: {} for e in EXTR}
    for e in EXTR:
        L = lists[e]
        L["self"] = bag_scores(P / "ranker_det_v1/run1/A_cands", e, range(5), ex)
        L["self2"] = bag_scores(P / "ranker_floor_v3/A_cands", e, range(5, 10), ex)
        L["B12"] = bag_scores(P / "p011/B12_cands", e, range(5), ex)
        L["A"] = bag_ranks(P / "p005_cands", e, range(5))
        L["App"] = bag_ranks(P / "p008/own_b_cands", e, range(5))
        for part in ("self2", "B12", "A", "App"):
            for w in WS:
                L[f"rrf_{part}_w{w}"] = fuse(L["self"], L[part], w)
        for name, c in L.items():
            od = OUT / name / e
            od.mkdir(parents=True, exist_ok=True)
            c.to_parquet(od / "cands_s0.parquet", index=False)
        print(e, "lists", len(L), flush=True)

    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    rows = []
    for e in EXTR:
        for p in NAT_PANELS:
            if p not in EXTR[e]:
                continue
            cover = coverage_keys(srcs, j_keys, p)[0]
            for name, c in lists[e].items():
                r = ranks_from_candidates(c, q, p, cover, declared)
                t = panel_metrics(q, r, cover, cover, p)["table"]
                rows.append(pd.DataFrame({"extraction": e, "panel": p, "list": name, "qid": t.index,
                                          "covered": t["covered"].to_numpy(), "rank": t["rank"].to_numpy(),
                                          "rr": t["rr"].to_numpy()}))
    pm = pd.concat(rows, ignore_index=True)
    EVID.mkdir(parents=True, exist_ok=True)
    pm.to_parquet(EVID / "per_molecule.parquet", index=False)

    rng = np.random.default_rng(0)
    res = {"rule": {"top": TOP, "k0": K0, "w_judge": 0.6, "w_record": 1.0}, "panels": {}}
    for p in NAT_PANELS:
        x = pm[pm["panel"] == p]
        wide = x.pivot_table(index=["extraction", "qid"], columns="list", values="rr")
        rank = x.pivot_table(index=["extraction", "qid"], columns="list", values="rank")
        cov = x[x["list"] == "self"].set_index(["extraction", "qid"])["covered"].reindex(wide.index)
        ext_mean = lambda s: float(s.groupby(level=0).mean().mean())  # 抽出ごとの平均 → 抽出平均
        out = {"n_mol_per_extraction": {k: int(v) for k, v in wide.groupby(level=0).size().items()},
               "single": {k: ext_mean(wide[k]) for k in wide.columns}}
        for w in WS:
            ident = wide[f"rrf_self2_w{w}"] - wide["self"]
            for part in ("B12", "A", "App"):
                d = wide[f"rrf_{part}_w{w}"] - wide[f"rrf_self2_w{w}"]
                # CI: 抽出ごとに分子 bootstrap の代わりに、(抽出, 分子) の差を抽出平均した分子差で bootstrap (J-alt は 3 抽出の平均)
                dm = d.groupby(level=1).mean()
                out[f"excess_rrf_{part}_w{w}"] = {"point": ext_mean(d), "ci": boot_ci(dm.to_numpy(), rng),
                                                  "rrf_minus_self": ext_mean(wide[f"rrf_{part}_w{w}"] - wide["self"]),
                                                  "identity_minus_self": ext_mean(ident)}
        for part in ("B12", "A", "App"):
            orc_p = np.maximum(wide["self"], wide[part])
            orc_i = np.maximum(wide["self"], wide["self2"])
            rc = rank[cov.astype(bool)]
            rc = rc.where((rc > 0) & (rc <= 25), 26)
            top1_only = lambda a, b: float(((wide[a] == 1) ^ (wide[b] == 1)).mean())
            out[f"oracle_{part}"] = {"excess": ext_mean(orc_p - orc_i), "oracle_P": ext_mean(orc_p), "oracle_self2": ext_mean(orc_i),
                                     "spearman_P": float(rc["self"].corr(rc[part], method="spearman")),
                                     "spearman_self2": float(rc["self"].corr(rc["self2"], method="spearman")),
                                     "top1_xor_P": top1_only("self", part), "top1_xor_self2": top1_only("self", "self2")}
        res["panels"][p] = out
    ja = res["panels"]["J-alt"]["excess_rrf_B12_w0.6"]
    res["gate"] = {"quantity": "J-alt excess RRF B12 w=0.6 (point)", "point": ja["point"], "threshold": 0.0018,
                   "pass": bool(ja["point"] >= 0.0018)}
    (EVID / "g0a.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res["gate"], ensure_ascii=False))
    for p, o in res["panels"].items():
        print(p, "single", {k: round(v, 4) for k, v in o["single"].items()})
        for k, v in o.items():
            if k.startswith(("excess", "oracle")):
                print(" ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
