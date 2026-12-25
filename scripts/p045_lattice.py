"""PROP-045 確認 1 (方法 A): 1 候補だけの提出 (score = k/n) の LB 表示値から public の分子数 n の候補を絞る。

1 行 1 候補の提出は分子ごとに 0 か 1 しか取らないので、public の score は k/n (k = 当たった分子数) の格子に乗る。
表示は小数 3 桁。丸め (四捨五入) と切り捨ての両方で、どの n なら全ての報告値が格子と両立するかを数える。
報告値は他チームの discussion の数字 (自チームに 1 候補の提出は無い)。報告の正しさは検証できないので、
「1 本だけ報告が誤り」の場合 (3 本のうち 2 本と両立) も出す。

使い方: .venv/bin/python scripts/p045_lattice.py  → experiments/evidence/p045/lattice.json
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/evidence/p045/lattice.json"

# 1 候補だけの提出の public LB 報告値 (出典は topic id、本文は experiments/evidence/p045/)
PROBES = {
    "742088_A2_twin_only": 0.275,  # 2026-09-19、旧 metric (stereo 除去前)・m/z 修正前。分子集合は同じ
    "742088_B2_rank2_only": 0.055,
    "748029_rank1_only": 0.426,  # 2026-10-10、現 metric
    "lszlst_probe_top1": 0.370,  # 公開 kernel lszlst/casmi26-casmi26-probe-top1 (2026-10-09、v180 の list を 1 本に切る、PROP-041 p041-s1)
}
# 上位 2 本に切った probe: score = (k1 + k2/2)/n。k1 は top1 と同じ提出の当たり数 (同じ list を切ったもの)
TOP2 = ("lszlst_probe_top1", "lszlst_probe_top2", 0.401)
N_RANGE = range(40, 451)


def fits(n: int, v: float, mode: str) -> list[int]:
    ks = []
    for k in range(n + 1):
        x = k / n
        if mode == "round" and abs(x - v) <= 0.0005 + 1e-12:
            ks.append(k)
        if mode == "trunc" and v - 1e-12 <= x < v + 0.001 - 1e-12:
            ks.append(k)
    return ks


def fits_top2(n: int, v1: float, v2: float, mode: str) -> bool:
    """top1 が k1/n、top2 が (k1 + k2/2)/n で両方の表示値と両立する整数 k1, k2 があるか。"""
    for k1 in fits(n, v1, mode):
        for k2 in range(0, n - k1 + 1):
            x = (k1 + k2 / 2) / n
            if mode == "round" and abs(x - v2) <= 0.0005 + 1e-12:
                return True
            if mode == "trunc" and v2 - 1e-12 <= x < v2 + 0.001 - 1e-12:
                return True
    return False


def main():
    res = {"probes": PROBES, "n_range": [N_RANGE.start, N_RANGE.stop - 1], "modes": {}}
    for mode in ["round", "trunc"]:
        per = {name: [n for n in N_RANGE if fits(n, v, mode)] for name, v in PROBES.items()}
        per["lszlst_probe_top1+top2"] = [n for n in N_RANGE if fits_top2(n, PROBES[TOP2[0]], TOP2[2], mode)]
        allp = sorted(set.intersection(*(set(x) for x in per.values())))
        two = {}
        for a, b in combinations(per, 2):
            s = sorted(set(per[a]) & set(per[b]))
            two[f"{a}+{b}"] = s
        # 偶然の両立率: 範囲の n のうち各報告値と両立する割合
        frac = {name: round(len(x) / len(N_RANGE), 3) for name, x in per.items()}
        allp = sorted(set.intersection(*(set(x) for x in per.values())))
        res["modes"][mode] = {
            "n_fit_all": allp,
            "n_fit_pairs": two,
            "frac_n_fit_each": frac,
            "check_n": {str(n): {name: bool(n in per[name]) for name in per} for n in [100, 127, 130, 133, 200, 267, 291, 300, 345, 400]},
            "n_fit_all_but_one": {drop: sorted(set.intersection(*(set(per[k]) for k in per if k != drop))) for drop in per},
        }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for mode, r in res["modes"].items():
        print(f"[{mode}] 全部と両立: {r['n_fit_all']}")
        for k, v in r["n_fit_all_but_one"].items():
            print(f"   {k} を除く全部と両立: {v}")
        print(f"   各報告値と偶然両立する n の割合: {r['frac_n_fit_each']}")
        for n, d in r["check_n"].items():
            print(f"   n={n}: {d}")


if __name__ == "__main__":
    main()
