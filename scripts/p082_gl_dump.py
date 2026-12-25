"""PROP-082 害の確認用: 攻めの再生 (PROP-076/079) の GL の候補の公式 GLACIER の予測スペクトルを保存する。**.venv_fwd 専用** (GPU)。

入力の items = data/processed/p067/eval/items_<panel>.json (攻めの cell 15 の gl_items と同じ候補・spectrum) に、再生の GL の点
(kroot の gl_out.json + p071 で足した点、p079_replay.build_inputs と同じ) にあって items に無い候補を同じ分子の cands の末尾に足したもの。
runner・引数・保存の形は scripts/p081_gl_dump.py をそのまま使う (INP / OUT だけ差し替えて main を呼ぶ)。
検査: (1) 保存物から組み直した点 = runner の gl_out (p081_gl_dump の中で assert)
      (2) p067 の O (同じ公式 ckpt・同じ items) の点との差 (記録だけ。候補を足すと batch の構成が変わり、GLACIER の予測が少し動く:
          e180_400 で最大 0.007。同じ候補でも batch で点が揺れる = 提出 NB の点もこの幅で揺れる)
      (3) 再生で使う GL の点との差 (記録だけ。E180 の kroot の点は p067 の O と最大 0.025 違うことが分かっている)
出力: data/processed/p082/items/<panel>.json・data/processed/p082/pred/<panel>/{gl_out.json,pred_index.parquet,pred_peaks.npz,done.json}・
      experiments/evidence/p082-g0/dump_<panel>.json
実行: CUDA_VISIBLE_DEVICES=<1-3> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082_gl_dump.py --panel mb116
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
P82 = ROOT / "data/processed/p082"
EV = ROOT / "experiments/evidence/p082-g0"


def replay_gl(panel):
    """p079_replay.build_inputs の GL (kroot の gl_out + p071 の追加、追加は既存を上書きしない)。"""
    import p070_gate0 as G
    import p071_replay as R
    wk = os.path.join(G.ROOT, G.PANELS[panel], G.WK)
    GL = json.load(open(os.path.join(wk, "gl_work", "gl_out.json")))
    for m, d in R._load_add(R.pdir(panel), "gl").items():
        t = GL.setdefault(m, {})
        for c, v in d.items():
            if c not in t:
                t[c] = v
    return GL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True, choices=["e180_400", "e180_rest1172", "mb116"])
    a = ap.parse_args()
    p = a.panel
    GL = replay_gl(p)
    items = json.load(open(ROOT / f"data/processed/p067/eval/items_{p}.json"))
    by = {it["mid"]: it for it in items}
    n_add = 0
    for m, d in GL.items():
        need = [c for c, v in d.items() if v is not None]
        if not need:
            continue
        assert m in by, f"{m}: GL の点があるのに p067 の items に分子が無い"
        have = set(by[m]["cands"])
        extra = [c for c in need if c not in have]
        by[m]["cands"] = list(by[m]["cands"]) + extra
        n_add += len(extra)
    (P82 / "items").mkdir(parents=True, exist_ok=True)
    json.dump(items, open(P82 / f"items/{p}.json", "w"))
    print(p, "items", len(items), "cands", sum(len(i["cands"]) for i in items), "added", n_add, flush=True)

    if not (P82 / f"pred/{p}/done.json").exists():       # 保存物があれば dump は飛ばして検査だけ
        import p081_gl_dump as D
        D.INP, D.OUT = P82 / "items", P82 / "pred"
        sys.argv = [sys.argv[0], "--names", p]
        D.main()
    import numpy as np

    new = json.load(open(P82 / f"pred/{p}/gl_out.json"))
    O = json.load(open(ROOT / f"data/processed/p067/gl/O/{p}/gl_out.json"))
    do, dr = [], []
    n_none_new = 0
    for m, d in GL.items():
        for c, v in d.items():
            if v is None:
                continue
            w = new.get(m, {}).get(c)
            if w is None:
                n_none_new += 1
                continue
            dr.append(abs(v - w))
            o = O.get(m, {}).get(c)
            if o is not None:
                do.append(abs(o - w))
    assert n_none_new == 0, f"{p}: 再生で点のある候補 {n_none_new} が保存物で None"

    def q(x):
        x = np.asarray(x)
        return {"n": int(len(x)), "max_abs": float(x.max()), "p99": float(np.quantile(x, 0.99)), "median": float(np.median(x)),
                "frac_gt_1e-6": float((x > 1e-6).mean())}
    rep = {"panel": p, "items_mol": len(items), "added_cands": n_add, "vs_p067_O": q(do), "vs_replay_gl": q(dr),
           "done": json.load(open(P82 / f"pred/{p}/done.json"))}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"dump_{p}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
