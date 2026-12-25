"""PROP-067 副 arm F25Na の読み (§3.5、主の判定・提出には使わない)。.venv で動かす。

S1 = [M+Na]+ の spectrum だけで付けた GL の同式の対の正答率 (pair_b1 = train に無い decoy) を O / F25_s1 / F25Na_s1 で。
     層 = panel (J-alt は MSG 外/内) × 分子の adduct の組 (Na だけ / 両方 = [M+H]+ もある)
S2 = F25Na_s1 − F25_s1 の [M+H]+ の量 (C1・V1・V2・C3)。床 = 主の判定の |F25_s1 − F25_s2|。
     点推定 < −0.010 かつ < −2 × 床 なら「落ちた」
読むもの: experiments/evidence/p067-judge/per_molecule.parquet (p067_judge.py を F25Na_s1 込みで回したもの)・judge_main.json (床)
出力: experiments/evidence/p067-f25na/{na.json,s1_per_molecule.parquet}
実行: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p067_na.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import paired_delta_ci  # noqa: E402

JD = ROOT / "experiments/evidence/p067-judge"
EV = ROOT / "experiments/evidence/p067-f25na"
TAGS = ["O", "F25_s1", "F25Na_s1"]


def d_ci(a, b):
    m, (lo, hi) = paired_delta_ci(a.to_numpy(), b.to_numpy())
    return {"d": round(m, 4), "ci": [round(lo, 4), round(hi, 4)], "up": int((b > a).sum()), "down": int((b < a).sum())}


def main():
    pm = pd.read_parquet(JD / "per_molecule.parquet")
    assert set(TAGS) <= set(pm.tag), f"tag が足りない: {set(pm.tag)}"
    floor = json.load(open(JD / "judge_main.json"))["verdict"]["floor"]
    out = {"S1": {}, "S2": {}}
    # S1
    na = pm[pm.set.eq("JNa")]
    has_h = set(pm[pm.set.eq("J")].mid)
    na = na.assign(group=na.mid.map(lambda m: "both" if m in has_h else "na_only"))
    na = na.assign(layer=na.panel + na.in_msg.map({True: ":msg_in", False: ":msg_out"}).where(na.panel.eq("J-alt"), ""))
    w = na.pivot_table(index=["mid", "layer", "group"], columns="tag", values="pair_b1").reset_index().dropna(subset=TAGS)
    EV.mkdir(parents=True, exist_ok=True)
    w.to_parquet(EV / "s1_per_molecule.parquet", index=False)
    for (lay, grp), g in list(w.groupby(["layer", "group"])) + [((lay, "all"), g) for lay, g in w.groupby("layer")]:
        rec = {"n": int(len(g)), **{t: round(float(g[t].mean()), 4) for t in TAGS}}
        if len(g) >= 5:
            rec["F25Na-O"] = d_ci(g["O"], g["F25Na_s1"])
            rec["F25-O"] = d_ci(g["O"], g["F25_s1"])
            rec["F25Na-F25"] = d_ci(g["F25_s1"], g["F25Na_s1"])
        out["S1"][f"{lay}|{grp}"] = rec
    # S2
    h = pm[pm.set.eq("J")]
    lay = {"J-e180": h.panel.eq("J-e180"), "J-np": h.panel.eq("J-np"),
           "J-alt_struct_only": h.panel.eq("J-alt") & h.in_msg.eq(True) & h.spec_msg.eq(False),
           "J-alt_msg_out": h.panel.eq("J-alt") & h.in_msg.eq(False), "J-alt_msg_in": h.panel.eq("J-alt") & h.in_msg.eq(True)}
    for name, msk in lay.items():
        for col in ("pair_b1", "rr"):
            x = h[msk].pivot_table(index="mid", columns="tag", values=col)
            if not {"F25_s1", "F25Na_s1"} <= set(x.columns):     # J-e180 は A v2 の list が無く rr が全部欠測
                continue
            x = x.dropna(subset=["F25_s1", "F25Na_s1"])
            if len(x) < 10:
                continue
            r = d_ci(x["F25_s1"], x["F25Na_s1"])
            f = floor.get(f"J:{name}:{col}", 0.0)
            r.update(n=int(len(x)), floor=f, dropped=bool(r["d"] < -0.010 and r["d"] < -2 * f))
            out["S2"][f"{name}:{col}"] = r
    vs = json.load(open(ROOT / "experiments/evidence/p067-train/valsplit_F25Na_s1.json"))
    out["valsplit"] = {k: {p: round(v[p]["val_loss"], 4) for p in ("EO", "MSG")} for k, v in vs.items() if isinstance(v, dict)}
    (EV / "na.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
