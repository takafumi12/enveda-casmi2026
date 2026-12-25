"""PROP-121 実装レビュー m1: GL/ICE/GL2 の被覆 (n_mols_covered 等) が α_d の NB と v5 の NB で同じか (記述)。

各 lane の nbrun の meta (kaggle/working/{ice_work,gl_work,gl_work2}/*.meta.json) を
α_d (p121/smoke/<lane>) と v5 (p112/runs/9c/<lane>、visible は p112/smoke/visible) で並べる。
off の lane (visible_off・mb32_off) は v5 と同じになるはず (N3 の副検査)。
出力: experiments/evidence/p121-smoke/m1_cover.json (集計だけ、分子ごとの表は出さない)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DP = (ROOT / "data" / "processed").resolve()
OUT = ROOT / "experiments" / "evidence" / "p121-smoke" / "m1_cover.json"
KEYS = ("n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored", "seconds")
STAGES = {"ICE": "ice_work/ice_out.json.meta.json", "GL": "gl_work/gl_out.json.meta.json",
          "GL2": "gl_work2/gl_out.json.meta.json"}
PAIRS = {l: (DP / f"p121/smoke/{l}", DP / f"p112/runs/9c/{l}")
         for l in ("e180_400", "rest_0", "rest_1", "rest_2", "mb32", "jnp_c1")}
PAIRS["visible"] = (DP / "p121/smoke/visible", DP / "p112/smoke/visible")
PAIRS["visible_off"] = (DP / "p121/smoke/visible_off", DP / "p112/smoke/visible")
PAIRS["mb32_off"] = (DP / "p121/smoke/mb32_off", DP / "p112/runs/9c/mb32")


def meta(run: Path, rel: str):
    f = run / "kroot/kaggle/working" / rel
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {k: d.get(k) for k in KEYS}


res, n_cmp = {}, 0
for lane, (a, b) in PAIRS.items():
    assert a.exists(), f"α_d の run が無い: {a}"
    assert b.exists(), f"v5 の run が無い: {b}"
    res[lane] = {}
    for st, rel in STAGES.items():
        ma, mb = meta(a, rel), meta(b, rel)
        row = {"alpha_d": ma, "v5": mb}
        if ma and mb:
            n_cmp += 1
            row["covered_same"] = ma["n_mols_covered"] == mb["n_mols_covered"]
            row["scored_same"] = ma["n_mols_scored"] == mb["n_mols_scored"]
            row["cands_ratio"] = round(ma["n_cands"] / mb["n_cands"], 4) if mb["n_cands"] else None
            row["secs_ratio"] = (round(ma["seconds"] / mb["seconds"], 3)
                                 if ma.get("seconds") and mb.get("seconds") else None)
        res[lane][st] = row
assert n_cmp > 0, "比べた meta が 0 件 (配線切れ)"
summary = {st: {"covered_same": [l for l in res if res[l][st].get("covered_same")],
                "covered_diff": [l for l in res if res[l][st].get("covered_same") is False],
                "missing": [l for l in res if "covered_same" not in res[l][st]]}
           for st in STAGES}
OUT.write_text(json.dumps({"rules": __doc__, "n_compared": n_cmp, "summary": summary, "lanes": res},
                          ensure_ascii=False, indent=1))
for st, s in summary.items():
    print(st, "同じ", len(s["covered_same"]), "違う", s["covered_diff"], "欠け", s["missing"])
for lane in res:
    print(lane, {st: (r.get("alpha_d") or {}).get("n_mols_covered") for st, r in res[lane].items()},
          {st: (r.get("v5") or {}).get("n_mols_covered") for st, r in res[lane].items()},
          {st: r.get("cands_ratio") for st, r in res[lane].items()})
