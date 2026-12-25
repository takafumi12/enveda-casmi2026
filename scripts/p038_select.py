#!/usr/bin/env python3
"""PROP-038 §2.2 B3: J を開く前に val (hard-neg top-1、最終 step) で D0 (seed 0) と D1 から 1 本を選ぶ。D1 の延長の規則もここで判定。

延長: D1 (1 epoch) の val が後半 1/4 (75% の step 以降の最初の val → 最終) で +0.005 以上伸びていれば、2 epoch を 1 回だけ (tag _e2)。
  --after-ext: 延長後の d1_s0_e2 を D1 として比べ直す。
出力: experiments/evidence/p038-g0/select.json ({"extend": bool, "chosen": "d0s0" | "d1s0" | "d1s0_e2", ...})
  .venv/bin/python scripts/p038_select.py [--after-ext]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
H = ROOT / "data/processed/p038/head"
OUT = ROOT / "experiments/evidence/p038-g0/select.json"

ap = argparse.ArgumentParser()
ap.add_argument("--after-ext", action="store_true")
a = ap.parse_args()
d0 = json.load(open(H / "d0_s0.json"))
d1 = json.load(open(H / "d1_s0.json"))
hist = d1["hist"]
q3 = next(h for h in hist if h["step"] >= 0.75 * d1["steps"])
gain = hist[-1]["val_hardneg_top1"] - q3["val_hardneg_top1"]
res = {"d0s0_val": d0["final_val_hardneg_top1"], "d0s1_val": json.load(open(H / "d0_s1.json"))["final_val_hardneg_top1"],
       "d1s0_val": d1["final_val_hardneg_top1"], "d1_last_quarter_gain": round(gain, 4), "d1_q3_step": q3["step"],
       "extend": bool(gain >= 0.005 and not a.after_ext)}
d1_tag, d1_val = "d1s0", d1["final_val_hardneg_top1"]
if a.after_ext:
    e2 = json.load(open(H / "d1_s0_e2.json"))
    res["d1s0_e2_val"] = e2["final_val_hardneg_top1"]
    d1_tag, d1_val = "d1s0_e2", e2["final_val_hardneg_top1"]
res["chosen"] = None if res["extend"] else (d1_tag if d1_val > res["d0s0_val"] else "d0s0")
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res))
