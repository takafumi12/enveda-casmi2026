#!/usr/bin/env python3
"""info-nonmh-bound の要約: nonmh_per_mol.parquet → experiments/evidence/info-preproc/nonmh_summary.json
上限の算術 (E180 の +0.02 と同じ形): Δ_LB = f_non × r_pc × g_MH × (1 − r_non / r_MH)
  f_non = test で MH の無い分子の割合 (旧: 0.23 [推]、新: np-examples を 3.75 本/分子に抽出して数える)
  r_pc  = PubChem だけの層の割合 0.35 [仮定] (gap-to-top)
  g_MH  = MH の分子が PubChem だけの層で得ている 1 分子あたりの MRR。旧 +0.02 を逆算して 0.02 / (0.23 × 0.35 × gap_E180)
  r_non / r_MH = F100 の上位 25 率の比 (旧: E180 / 新: J-np の抽出)。最終 25 本率がこの比に比例すると [仮定]
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/info_nonmh_summary.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/path/to/enveda/data")
D = DATA / "processed/info-preproc"
EV = ROOT / "experiments/evidence/info-preproc"
R_PC = 0.35
F_OLD = 0.23
OLD_BOUND = 0.02


def r3(x):
    return round(float(x), 4)


def per_variant(df, v, n_all):
    s = df[df.variant == v]
    assert len(s) == n_all, (v, len(s))
    w = s[s.n_window > 0]
    non = s[s.layer != "MH"]
    comp = {k: int(c) for k, c in non["sub"].value_counts().items()}
    has_nh4 = int(non.adducts.str.contains(r"\[M\+NH4\]\+").sum())
    rate = {k: (r3(g.top25.mean()), int(len(g))) for k, g in w.groupby("layer")}
    r_mh = w[w.layer == "MH"].top25.mean()
    r_non = w[w.layer != "MH"].top25.mean()
    f_non = float((s.layer != "MH").mean())
    # 層の水準で「MH 並み」にした上位 25 率の上げ幅 (分子の難しさは交絡、下の paired で補う)
    d_layer = float(((w.layer != "MH") * (r_mh - w.top25)).sum() / len(w))
    return dict(f_non=r3(f_non), n_non=int(len(non)), comp_non=comp, non_with_NH4=has_nh4,
                n_spec_mean=r3(s.n_spec.mean()), rate=rate, r_MH=r3(r_mh), r_non=r3(r_non),
                gap_rel=r3(1 - r_non / r_mh), d_top25_layer=r3(d_layer))


def main():
    df = pd.read_parquet(D / "nonmh_per_mol.parquet")
    n_all = 250
    assert df[df.variant == "all16"].molecule_id.nunique() == n_all
    empty = int((df[df.variant == "all16"].n_window == 0).sum())
    out = dict(n_mol=n_all, empty_window=empty)
    v_all = per_variant(df, "all16", n_all)
    out["all16 (p048 と同じ先頭 16 本、平均 4.74 本)"] = v_all
    res = {}
    for sch in ("thin", "pois"):
        rows = [per_variant(df, f"{sch}_{sd}", n_all) for sd in range(10)]
        agg = {}
        for k in ("f_non", "r_MH", "r_non", "gap_rel", "d_top25_layer", "n_spec_mean"):
            xs = np.array([r[k] for r in rows], float)
            agg[k] = dict(mean=r3(xs.mean()), min=r3(xs.min()), max=r3(xs.max()))
        comp = pd.DataFrame([r["comp_non"] for r in rows]).fillna(0)
        nn = np.array([r["n_non"] for r in rows], float)
        agg["comp_non_share_mean"] = {k: r3((comp[k] / nn).mean()) for k in comp.columns}
        agg["non_with_NH4_share_mean"] = r3(np.mean([r["non_with_NH4"] / r["n_non"] for r in rows]))
        lay = {}
        for L in ("MH", "posnon", "neg"):
            xs = np.array([r["rate"].get(L, (np.nan, 0))[0] for r in rows], float)
            ns = np.array([r["rate"].get(L, (np.nan, 0))[1] for r in rows], float)
            lay[L] = dict(top25_mean=r3(np.nanmean(xs)), min=r3(np.nanmin(xs)), max=r3(np.nanmax(xs)), n_mean=r3(ns.mean()))
        agg["top25_by_layer"] = lay
        res[sch] = dict(per_seed=rows, agg=agg)
    # paired (thin): MH が抜けた分子で、同じ本数の MH 行にしたときの上位 25
    pd_rows = []
    for sd in range(10):
        a = df[(df.variant == f"thin_{sd}") & (df.n_window > 0)].set_index("molecule_id")
        b = df[(df.variant == f"mh_{sd}") & (df.n_window > 0)].set_index("molecule_id")
        non = a[a.layer != "MH"]
        both = non.index.intersection(b.index)
        nomh_lib = non.index.difference(b.index)
        d_pair = float((b.loc[both].top25.astype(int) - non.loc[both].top25.astype(int)).sum())
        r_mh = a[a.layer == "MH"].top25.mean()
        d_rest = float((r_mh - non.loc[nomh_lib].top25).sum())
        pd_rows.append(dict(seed=sd, n_non=int(len(non)), n_pair=int(len(both)), n_no_mh_in_lib=int(len(nomh_lib)),
                            pair_top25_non=r3(non.loc[both].top25.mean()), pair_top25_mh=r3(b.loc[both].top25.mean()),
                            d_top25_pair_plus_layer=r3((d_pair + d_rest) / len(a))))
    pp = pd.DataFrame(pd_rows)
    res["thin_paired"] = dict(per_seed=pd_rows, agg={k: dict(mean=r3(pp[k].mean()), min=r3(pp[k].min()), max=r3(pp[k].max()))
                                                    for k in ("pair_top25_non", "pair_top25_mh", "d_top25_pair_plus_layer", "n_pair")})
    out["samples"] = res
    # E180 の F100 水準 (p048 の ranks、E180 全 1572、先頭 16 本) — 旧の上限の比較相手
    pr = pd.read_parquet(DATA / "processed/p048/ranks.parquet")
    pt = pd.read_parquet(DATA / "processed/p048/tasks_meta.parquet")
    e = pt.merge(pr, on="k")
    e = e[(e.panel == "E180") & (e.n_window > 0)]
    assert len(e) > 1500
    e["top25"] = e.f100_all_ll_rank <= 25
    e_mh = e[e.group == "MH"].top25.mean()
    e_non = e[e.group != "MH"].top25.mean()
    e_pos = e[~e.group.isin(["MH", "neg"])].top25.mean()
    gap_e = 1 - e_non / e_mh
    out["E180_F100"] = dict(n=int(len(e)), r_MH=r3(e_mh), r_non=r3(e_non), r_posnon=r3(e_pos), f_non=r3((e.group != "MH").mean()),
                            gap_rel=r3(gap_e), non_comp={k: int(v) for k, v in e[e.group != "MH"].group.value_counts().items()})
    g_mh = OLD_BOUND / (F_OLD * R_PC * gap_e)
    th = res["thin"]["agg"]
    po = res["pois"]["agg"]
    def bound(f, gap):
        return f * R_PC * g_mh * gap
    b_th = bound(th["f_non"]["mean"], th["gap_rel"]["mean"])
    b_lo = min(bound(r["f_non"], r["gap_rel"]) for r in res["thin"]["per_seed"])
    b_hi = max(bound(r["f_non"], r["gap_rel"]) for r in res["thin"]["per_seed"])
    b_po = bound(po["f_non"]["mean"], po["gap_rel"]["mean"])
    out["bound"] = dict(
        formula="Δ_LB = f_non × r_pc × g_MH × (1 − r_non/r_MH)、g_MH は旧の +0.02 から逆算 (= 0.02 / (0.23 × 0.35 × gap_E180))",
        r_pc=R_PC, f_old=F_OLD, old_bound=OLD_BOUND, g_MH_implied=r3(g_mh),
        thin=dict(f_non=th["f_non"]["mean"], gap_rel=th["gap_rel"]["mean"], bound=r3(b_th), bound_seed_min=r3(b_lo), bound_seed_max=r3(b_hi),
                  ratio_to_old=r3(b_th / OLD_BOUND)),
        pois=dict(f_non=po["f_non"]["mean"], gap_rel=po["gap_rel"]["mean"], bound=r3(b_po), ratio_to_old=r3(b_po / OLD_BOUND)),
        all16=dict(f_non=v_all["f_non"], gap_rel=v_all["gap_rel"], bound=r3(bound(v_all["f_non"], v_all["gap_rel"]))),
        thin_split=dict(
            posnon=r3(th["f_non"]["mean"] * (1 - th["comp_non_share_mean"].get("neg", 0)) * R_PC * g_mh
                      * (1 - th["top25_by_layer"]["posnon"]["top25_mean"] / th["r_MH"]["mean"])),
            neg=r3(th["f_non"]["mean"] * th["comp_non_share_mean"].get("neg", 0) * R_PC * g_mh
                   * (1 - th["top25_by_layer"]["neg"]["top25_mean"] / th["r_MH"]["mean"])),
            note="正イオン非 MH (NH4・Na・H2O) と負イオンだけの分子の寄与に分けた上限 (層ごとの率で)"),
        r_pc_range=dict(lo_0p25=r3(b_th * 0.25 / R_PC), hi_0p50=r3(b_th * 0.50 / R_PC)),
        note=("F100 の窓 (正解 exact mass ±10 ppm、pctier) の上位 25 率で層の差を測り、最終の MRR がこの比に比例すると置いた [仮定]。"
              "J-np は MSG 内 193/197・正解が有名 (memory panel-truth-popularity-flips-sign) で、F100 は J を学習していない"),
    )
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / "nonmh_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("n_mol", "empty_window", "E180_F100", "bound")}, ensure_ascii=False, indent=1))
    print(json.dumps(out["all16 (p048 と同じ先頭 16 本、平均 4.74 本)"], ensure_ascii=False))
    print(json.dumps({k: res[k]["agg"] for k in res}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
