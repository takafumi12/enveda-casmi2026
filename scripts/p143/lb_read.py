"""PROP-143 の LB (提出 58307231) を submission-p143-rule の帯で読む (記述)。

入力: p143-s0a/lb_band.json (帯)・submission-p143-rule の skew 補正の中心・Web の版 2 の casmi_health と pull した NB
      (data/processed/p143/web/p143v2/{pull,out}、`scripts/kg.sh kernels pull|output` で取得)。
出力: experiments/evidence/submission-p143-lb/lb.json
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "experiments/evidence"
band = json.load(open(EV / "p143-s0a/lb_band.json"))["bands"]["main"]
m = band["main"]
LB, OPP = 0.384, 0.401
obs = round(LB - OPP, 4)
rng = [round(obs - 0.001, 4), round(obs + 0.001, 4)]  # 両方の LB の 3 桁の丸め
se, tau, ctr = m["se"], m["tau"], m["center"]
sd = math.hypot(se, tau)
lo, hi = m["delta"]
CTR_SKEW = 0.0002  # submission-p143-rule の H_loc_skew.center
W = {"C1": 0.2, "C2a": 0.3, "C2b": 0.3}
parts = m["parts"]
ctr_noc2a = m["rho"] * (W["C1"] * parts["C1"] + W["C2b"] * parts["C2b"])
RESID = 0.0265  # δ_R の LB の残差 (submission-p136d-lb の miss_vs_center)


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def dens(c, s):
    return math.exp(-0.5 * ((obs - c) / s) ** 2) / s


hyp = {
    "H_loc": ctr, "H_loc_skew": CTR_SKEW, "H_loc_noC2a": ctr_noc2a,
    "H_fam_f0.3": -RESID * 0.3, "H_fam_f0.5": -RESID * 0.5, "H_fam_f1.0": -RESID,
}
# H_loc 系は中心の不確かさ τ を含む sd、H_fam は登録 (p_below_lower) と同じく SE だけ
lik = {k: dens(c, sd if k.startswith("H_loc") else se) for k, c in hyp.items()}
ref = lik["H_loc"]
# 考察レビュー M3: sd を両仮説で √(SE²+τ²) にそろえた比 (こちらを主に読む)
lik_sym = {k: dens(c, sd) for k, c in hyp.items()}

web = ROOT / "data/processed/p143/web/p143v2"
nb_local = ROOT / "data/processed/kaggle_push/casmi26-p143-src/casmi26-p143.ipynb"


def code_cells(p):
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in json.load(open(p))["cells"] if c["cell_type"] == "code"]


a, b = code_cells(web / "pull/casmi26-p143-src.ipynb"), code_cells(nb_local)
assert len(a) == len(b) and len(a) > 0
health = json.load(open(web / "out/casmi_health.json"))
assert health["n_errors"] == 0 and health["sub_with_stereo"] == 0

out = {
    "ref": "58307231",
    "kernel": "kanekotakafumi/casmi26-p143-src version 2 (Web GPU T4、ユーザーの Save & Run All)",
    "submitted": "2026-11-13T11:35:51Z", "description": "PROP-143 dprime e1fz-qfull-NPfullRfz-guard",
    "status": "COMPLETE (hidden で完走・採点エラーなし)", "lb": LB, "lb_opp": OPP,
    "lb_opp_ref": "submission-p136d-lb (δ_R+守り、58263027)", "rule": "submission-p143-rule",
    "pair": {
        "obs": obs, "range_from_rounding": rng, "molecule_equiv_public": round(obs * 124, 2),
        "band_H_loc": [round(lo, 4), round(hi, 4)], "in_band": lo <= obs <= hi,
        "in_band_all_rounding": lo <= rng[0] and rng[1] <= hi,
        "dist_to_lower": round(obs - lo, 4), "sd_se_tau": round(sd, 4),
        "z_vs_H_loc_center": round((obs - ctr) / sd, 2), "p_le_obs_if_H_loc": round(phi((obs - ctr) / sd), 3),
        "band_H_loc_skew": [-0.0215, 0.0219], "z_vs_skew_center": round((obs - CTR_SKEW) / sd, 2),
        "center_noC2a": round(ctr_noc2a, 4), "z_vs_noC2a_center": round((obs - ctr_noc2a) / sd, 2),
    },
    "likelihood_rel_to_H_loc": {k: round(v / ref, 2) for k, v in lik.items()},
    "likelihood_rel_to_H_loc_sym": {k: round(v / lik_sym["H_loc"], 2) for k, v in lik_sym.items()},
    "likelihood_note": "観測の密度の比 (H_loc = 1)。H_loc 系の sd = √(SE²+τ²)、H_fam は登録どおり SE だけ。sd をそろえた比 (_sym) を主に読む: H_fam の側に弱く傾くが f の値の間では差がつかない。どの仮説も LB 1 本では選べない",
    "f_point": {
        "H_fam_only": round(obs / -RESID, 2), "H_loc_plus_fam": round((obs - ctr) / -RESID, 2),
        "f_se": round(se / RESID, 2), "f_se_with_tau": round(sd / RESID, 2),
        "note": "観測をそのまま割合 f に直した点。判定に使わない",
    },
    "shared_partner_note": "δ_R の 0.401 は 2 つの対 (δ_R − NP_full+守り の +0.024 と、この対) に逆の符号で入る。δ_R の公開の 124 分子での上振れ e は両方の対を逆向きに動かすので、『手元と LB が 2 回とも逆』は H_fam と同じく e でも生じる",
    "reading_registered": "inside: 帯の中 → H_loc と H_fam (f ≤ 0.5) を見分けられない。最終 2 本と最終の学習の版への採否は手元の層・test 型のマスの C1・LB をあわせてユーザーが決める",
    "web_W0": {
        "code_cells_identical": a == b, "n_code_cells": len(a),
        "nb_sha_local": hashlib.sha256(nb_local.read_bytes()).hexdigest()[:12],
        "gpu": health["gpu"], "internet": False, "datasets": 8,
        "health": {k: health[k] for k in ("n_errors", "sub_rows", "sub_with_stereo", "eng_nonempty", "rdkit_main", "secs")},
        "note": "Web の版 2 の出力は casmi_health.json だけ取得 (他のファイルは API 429)。可視 test の答えは見ない",
    },
}
(EV / "submission-p143-lb").mkdir(exist_ok=True)
json.dump(out, open(EV / "submission-p143-lb/lb.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("pair", "likelihood_rel_to_H_loc", "f_point")}, ensure_ascii=False))
print("W0", out["web_W0"]["code_cells_identical"], out["web_W0"]["n_code_cells"], out["web_W0"]["nb_sha_local"])
