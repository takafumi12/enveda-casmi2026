"""PROP-145 考察レビュー N4: MM2-A の smoke の NB の出力で、p145 − p143 で RR が動いた分子と p143 − δ_R (d136) で動いた分子の重なりを数える (記述)。

問い: 「145 の得は、143 が δ_R に対して失った分子を取り戻しただけか」。取り戻しだけなら δ_R に 1 項を載せても移らない。
採点は mm2a_nb_pair.py と同じ (casmi.metric の rank_of_truth、787 分子)。
出力: experiments/evidence/p145-lb/mm2a_overlap.json (集計だけ)
usage: PYTHONPATH=src scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p145/mm2a_overlap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm2a_nb_pair import ARMS, EVI, LANES, PR, rr_of  # noqa: E402

OUT = EVI / "p145-lb/mm2a_overlap.json"
EPS = 1e-9


def main() -> None:
    mc = json.load(open(EVI / "p145-smoke/mismatch_cause.json"))["identity_by_upstream"]
    rows = {a: [] for a in ARMS}
    jit = set()
    for lane in LANES:
        truth = pd.read_parquet(PR / f"p111/judge/comp/{lane}/truth.parquet")
        for a, d in ARMS.items():
            rows[a].append(rr_of(PR / d / lane / "kroot/kaggle/working/submission.csv", truth))
        u = mc[lane]
        jit |= set(u["bad_mols"]) | set(u["el_diff_mols"]) | set(u["A_diff_mols"])
    rr = {a: pd.concat(v) for a, v in rows.items()}
    d45 = rr["p145"] - rr["p143"]          # 145 の 1 項
    d3r = rr["p143"] - rr["d136"]          # 143 の C の替え (R → R-fz) と run の揺れ
    d5r = rr["p145"] - rr["d136"]
    m45, m3r = d45.abs().gt(EPS), d3r.abs().gt(EPS)
    both = m45 & m3r
    lost = d3r.lt(-EPS)                    # 143 が δ_R に対して失った分子
    gained = d3r.gt(EPS)
    up45, dn45 = d45.gt(EPS), d45.lt(-EPS)
    # 取り戻し = 143 で失い、145 で上がった分子。そのうち δ_R の RR 以上に戻った分子
    rec = lost & up45
    rec_full = rec & (rr["p145"] >= rr["d136"] - EPS)
    only45 = m45 & ~m3r
    res = dict(
        prop="PROP-145", id="submission-p145-lb", what="N4: p145−p143 と p143−d136 の動いた分子の重なり (MM2-A smoke、記述)",
        n_mol=int(len(d45)),
        moved=dict(p145_p143=int(m45.sum()), p143_d136=int(m3r.sum()), both=int(both.sum()),
                   p145_p143_only=int(only45.sum())),
        p143_d136_lost=int(lost.sum()), p143_d136_gained=int(gained.sum()),
        cross=dict(
            lost_and_145_up=int(rec.sum()), lost_and_145_up_back_to_d136_or_more=int(rec_full.sum()),
            lost_and_145_down=int((lost & dn45).sum()),
            gained_and_145_up=int((gained & up45).sum()), gained_and_145_down=int((gained & dn45).sum()),
        ),
        sum_rr=dict(
            p145_p143_all=round(float(d45.sum()), 4),
            p145_p143_on_overlap=round(float(d45[both].sum()), 4),
            p145_p143_on_lost=round(float(d45[lost].sum()), 4),
            p145_p143_only45=round(float(d45[only45].sum()), 4),
            p143_d136_all=round(float(d3r.sum()), 4),
            p143_d136_on_overlap=round(float(d3r[both].sum()), 4),
            p145_d136_all=round(float(d5r.sum()), 4),
        ),
        overlap_detail=dict(
            expected_if_independent=round(float(m45.sum() * m3r.sum() / len(d45)), 2),
            opposite_direction=int((both & (d45 * d3r < 0)).sum()), same_direction=int((both & (d45 * d3r > 0)).sum()),
            p145_equals_d136=int((both & d5r.abs().lt(EPS)).sum()),
        ),
        p143_d136_sum_rr_lost=round(float(d3r[lost].sum()), 4), p143_d136_sum_rr_gained=round(float(d3r[gained].sum()), 4),
        p145_d136_moved=dict(moved=int(d5r.abs().gt(EPS).sum()), up=int(d5r.gt(EPS).sum()), down=int(d5r.lt(-EPS).sum())),
        share_of_145_gain_on_143_lost=round(float(d45[lost].sum() / d45.sum()), 3),
        jitter=dict(n=len(jit), in_both=int(both[both.index.isin(sorted(jit))].sum())),
        note="p143−d136 は C の替え (NP_full@R → R-fz) に加え、136d と 143 の smoke の run の間の上流の揺れも含む (answer_match_136d_vs_143.json)",
    )
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
