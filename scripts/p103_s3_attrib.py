"""PROP-103 考察レビュー B1-B3: LB の対 (sub103 − δ4) の分子ごとの帰属と、中心の 5 項の会計。

入力: data/processed/p103/s3/i6_per_molecule.parquet (I6 の再生、sub103・p2nodv_s11・δ4・base_ag)
      data/processed/p103/s2/p2_per_molecule.parquet (P2 の s11・s12・P1・base_ag)
      experiments/evidence/submission-p103-lb/lb.json (chain の Pc・段 1 の群)
出力: experiments/evidence/submission-p103-lb/attrib.json

量は記述 (線にしない)。Pc の重み 0.10・0.515・0.385 (PROP-102 §3)。
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
W = {"jnp_c1": 0.10, "mb_np": 0.515, "e180_400": 0.385}

d = pd.read_parquet(ROOT / "data/processed/p103/s3/i6_per_molecule.parquet")
p2 = pd.read_parquet(ROOT / "data/processed/p103/s2/p2_per_molecule.parquet")
lb = json.loads((ROOT / "experiments/evidence/submission-p103-lb/lb.json").read_text())

mb = d[(d.panel == "mb116") & (~d.pep.astype(bool))].copy()
assert len(mb) == 32, len(mb)
p2mb = p2[(p2.panel == "mb116") & (~p2.pep.astype(bool))].set_index("molecule_id")
assert len(p2mb) == 32
mb = mb.set_index("molecule_id")
for c in ["rr_p1", "rr_p2s11", "rr_p2s12"]:
    mb[c] = p2mb[c]
    assert mb[c].notna().all(), c
# 同じ腕どうしで再生が揃っていること (base_ag は両方の表で同じ値)
assert (mb.rr_base_ag - p2mb.rr_base_ag).abs().max() < 1e-12

mb["pair"] = mb.rr_sub103 - mb.rr_delta4
cols = ["rr_delta4", "rr_base_ag", "rr_p1", "rr_p2s11", "rr_p2s12", "rr_p2nodv_s11", "rr_sub103"]
moved = mb[(mb[cols].sub(mb.rr_delta4, axis=0).abs() > 1e-9).any(axis=1)]
unit = W["mb_np"] / 32

rows = []
for mid, r in moved.iterrows():
    steps = {}
    for lab, a, b in [("e: δ4→base_ag", "rr_delta4", "rr_base_ag"), ("P1: pool だけ替える", "rr_base_ag", "rr_p1"),
                      ("P2: 表・D・ranker を pool_v1 で学び直す (s11)", "rr_p1", "rr_p2s11"),
                      ("nodv", "rr_p2s11", "rr_p2nodv_s11"), ("提出版 (sub103)", "rr_p2nodv_s11", "rr_sub103")]:
        if abs(r[b] - r[a]) > 1e-9:
            steps[lab] = round(float(r[b] - r[a]), 4)
    typ = {"steps": steps, "seed_s12_minus_s11": round(float(r.rr_p2s12 - r.rr_p2s11), 4),
           "pair_cancels": bool(abs(r.pair) < 1e-9)}
    rows.append({
        "molecule_id": mid,
        **{c: round(float(r[c]), 4) for c in cols},
        "pair_rr": round(float(r.pair), 4),
        "pair_pc": round(float(r.pair) * unit, 5),
        "type": typ,
    })
rows.sort(key=lambda x: x["pair_pc"])

# (e) 比べる相手の項 (base_ag − δ4) の MB 部分のうち NYUHMGANIQYFOK 1 分子の分
e_chain = lb["chain_second_forecast"]["base_ag − delta4"]
nyuh = mb.loc[[i for i in mb.index if "NYUHMGANIQYFOK" in i][0]]
e_nyuh = float(nyuh.rr_base_ag - nyuh.rr_delta4) * unit

# 中心の 5 項の会計: 中心 + (a)(b)(d)(e) + (c) の c1 部分 = 対の再生 (恒等)、さらに (c) の E180・MB 部分
center = 0.00145
g = lb["stage1_groups_non_c1"]
pair = lb["chain_second_forecast"]["sub103 − delta4"]["Pc"]
acc = {}
for s in ["seed0", "seed1", "avg"]:
    c_full = g[s]["Pc_no_c1"] + W["jnp_c1"] * g[s]["c1"]
    acc[s] = {
        "c_term": round(c_full, 4),
        "c_e180_mb_part": round(g[s]["Pc_no_c1"], 4),
        "sum_center_plus_terms": round(pair + g[s]["Pc_no_c1"], 4),
    }

# q の境の幅 (B4): d の ±1σ (帯の σ 0.0115)
gg, sig, dlb = 0.038, 0.0115, -0.022
pk = lambda x: norm.cdf((0.023 - x) / 0.020)
qx = {f"{lab}": round(1 - pk(gg - dd) / pk(gg), 3)
      for lab, dd in [("d", dlb), ("d+1sd", dlb + sig), ("d-1sd", dlb - sig)]}

out = {
    "note": "記述 (線にしない)。考察レビュー B1-B3・R4 の反映 (PROP-103 §7)",
    "mb_np_unit_pc_per_rr": round(unit, 5),
    "mb_np_moved": rows,
    "mb_np_pair_pc": round(float(mb.pair.mean()) * W["mb_np"], 5),
    "pair_pc_by_panel": {k: v["contrib"] for k, v in
                         lb["chain_second_forecast"]["sub103 − delta4"]["layers"].items()},
    "e_term": {"Pc": e_chain["Pc"], "mb_part": e_chain["layers"]["mb_np"]["contrib"],
               "nyuh_part": round(e_nyuh, 5), "nyuh_share_of_e": round(e_nyuh / e_chain["Pc"], 3),
               "nyuh_in_pair": round(float(nyuh.pair), 4)},
    "accounting": {"identity": "中心 + (a)+(b)+(d)+(e) + (c) の c1 部分 = 対の再生 Pc(sub103 − δ4) (恒等、同じ鎖の差の和)",
                   "pair_replay": pair, "by_seed": acc},
    "q_crossover_s1": qx,
}
p = ROOT / "experiments/evidence/submission-p103-lb/attrib.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
