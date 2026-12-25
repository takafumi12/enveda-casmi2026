"""PROP-072 案 1 の判定: test 型の近似 panel P (p072_panel.py) で PROP-067 の FT − 公式の pair を読む。.venv で動かす。

線は experiments/evidence/p072-prereg/rules.json (ledger p072-prereg、点の集計の前に固定)。点は p067_judge の分子ごとの値
(experiments/evidence/p067-judge/per_molecule.parquet、set = J) をそのまま使う (点付けのやり直しはしない)。
出力: experiments/evidence/p072-panel/judge.json
実行: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p072_judge.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import paired_delta_ci  # noqa: E402

EV = ROOT / "experiments/evidence/p072-panel"
RULES = ROOT / "experiments/evidence/p072-prereg/rules.json"


def delta(pm, mids, col, a, b):
    x = pm[pm.mid.isin(mids)]
    A = x[x.tag == a].set_index("mid")[col].dropna()
    B = x[x.tag == b].set_index("mid")[col].dropna()
    assert set(A.index) == set(B.index), f"{col}: arm 間で分子の集合が違う ({len(A)} vs {len(B)})"
    if len(A) < 5:
        return None
    B = B.reindex(A.index)
    m, (lo, hi) = paired_delta_ci(A.to_numpy(), B.to_numpy())
    return {"n": int(len(A)), "a": round(float(A.mean()), 4), "b": round(float(B.mean()), 4), "d": round(m, 4),
            "ci": [round(lo, 4), round(hi, 4)], "n_up": int((B > A).sum()), "n_down": int((B < A).sum()),
            "sd_mol": round(float((B - A).std()), 4)}


def read(d, floor):
    if d["d"] >= 0:
        return "not_captured"
    if d["ci"][1] < 0 and d["d"] < -2 * floor:
        return "captured"
    return "indeterminate"


def main():
    R = json.load(open(RULES))
    pan = pd.read_parquet(EV / "panel.parquet")
    pan = pan[pan.has_pair]
    assert len(pan) == 200, len(pan)
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule.parquet")
    pm = pm[pm.set == "J"]
    layers = {"P": pan.molecule_id, "J-e180_np": pan[pan.panel == "J-e180"].molecule_id,
              "J-np_msg_unseen": pan[pan.panel == "J-np"].molecule_id,
              "P_no_msg_sib": pan[pan.msg_sib_tc < 0.7].molecule_id}
    out = {"rules_fixed_at": R["fixed_at"], "layers": {}}
    for name, mids in layers.items():
        res = {}
        for col in ("pair_b1", "pair_all", "rr"):
            for a, b in (("O", "F25_s1"), ("O", "F50_s1"), ("F25_s1", "F25_s2")):
                v = delta(pm, set(mids), col, a, b)
                if v is not None:
                    res[f"{col}:{b}-{a}"] = v
        out["layers"][name] = res
    main_d = out["layers"]["P"]["pair_b1:F25_s1-O"]
    floor = abs(out["layers"]["P"]["pair_b1:F25_s2-F25_s1"]["d"])
    out["main"] = {**main_d, "floor": floor, "reading": read(main_d, floor)}
    out["secondary_readings"] = {f"{n}:{k}": read(v, floor) for n, r in out["layers"].items() for k, v in r.items()
                                 if k.endswith("F25_s1-O")}
    (EV / "judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
