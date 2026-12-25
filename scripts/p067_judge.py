"""PROP-067 の判定 (§3.2・§3.5、線は ledger p067-prereg と experiments/evidence/p067-prereg/rules.json)。.venv で動かす。

読むもの: data/processed/p067/eval/cand_meta.parquet (候補の役: truth / b1 = train に無い decoy / tr = train の decoy / av2 = A v2 の上位 25)・
          data/processed/p067/gl/<tag>/{J,JNa,mem}/gl_out.json・PROP-003 の cand_table (A v2 の順・点・式・is_truth)・mol_msg (MSG の層)
指標 (分子ごと):
  pair_b1  = 正解の点 > B1 decoy の点 の割合 (同点は負け)。正解の点か B1 decoy の点が 1 本も無い分子は外す (全 arm 共通の集合を assert)
  pair_all = B1 + train の decoy で同じ
  rr       = A v2 の上位 25 を gl_fuse.rerank_multi([{}, GL], [1, 1]) (cell 19 の分岐) で並べた正解の逆順位 (無ければ 0)
層: J-e180 / J-np / J-alt MSG 外 / J-alt MSG 内 / J-alt 構造だけ MSG 内 (in_msg ∧ ¬in_msg_spec_1.0) / mem-E / mem-O / Na は mid|Na
出力: experiments/evidence/p067-judge/{judge.json,per_molecule.parquet}
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p067_judge.py --tags O,F25_s1,F25_s2,F50_s1[,F25Na_s1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"))
import gl_fuse  # noqa: E402
from casmi.metric import paired_delta_ci  # noqa: E402

P67 = ROOT / "data/processed/p067"
EV = ROOT / "experiments/evidence/p067-judge"
RULES = ROOT / "experiments/evidence/p067-prereg/rules.json"


def load_gl(tag, s):
    p = P67 / f"gl/{tag}/{s}/gl_out.json"
    assert p.exists(), f"GL の点が無い: {p}"
    return json.load(open(p))


def pair(t, ds):
    ds = [d for d in ds if d is not None and np.isfinite(d)]
    if t is None or not np.isfinite(t) or not ds:
        return np.nan
    return float(np.mean([t > d for d in ds]))


def per_molecule(tag, meta, cand, mm):
    rows = []
    for s, suffix in (("J", ""), ("JNa", "|Na"), ("mem", "")):
        gl = load_gl(tag, s)
        sub = meta if s != "JNa" else meta[meta.role.isin(["truth", "b1", "tr"]) & meta.panel.str.startswith("J-")]
        if s == "J":
            sub = sub[sub.panel.str.startswith("J-")]
        elif s == "mem":
            sub = sub[sub.panel.str.startswith("mem-")]
        for mid, g in sub.groupby("mid"):
            sc = gl.get(str(mid) + suffix) or {}
            if not sc:
                continue
            t = g[g.role == "truth"].smiles.iloc[0]
            b1 = [sc.get(x) for x in g[g.role == "b1"].smiles]
            tr = [sc.get(x) for x in g[g.role == "tr"].smiles]
            rec = {"tag": tag, "set": s, "mid": mid, "panel": g.panel.iloc[0], "pair_b1": pair(sc.get(t), b1),
                   "pair_all": pair(sc.get(t), b1 + tr), "n_b1": len(b1), "rr": np.nan}
            if s == "J":
                c = cand.get(f"{g.panel.iloc[0]}:{mid}")
                if c is not None:
                    smis, base, forms, truth = c
                    o = gl_fuse.rerank_multi(smis, smis, base, forms, [{}, {k: v for k, v in sc.items() if v is not None}], [1.0, 1.0],
                                             top_n=len(smis))
                    pos = [i for i, j in enumerate(o) if truth[j]]
                    rec["rr"] = 1.0 / (pos[0] + 1) if pos and pos[0] < 25 else 0.0
            rows.append(rec)
    d = pd.DataFrame(rows)
    q = d.panel + ":" + d.mid.astype(str)
    d["in_msg"] = q.map(mm.in_msg)
    d["spec_msg"] = q.map(mm["in_msg_spec_1.0"])
    return d


def layer_masks(d):
    return {"J-e180": d.panel.eq("J-e180"), "J-np": d.panel.eq("J-np"),
            "J-alt_msg_out": d.panel.eq("J-alt") & d.in_msg.eq(False), "J-alt_msg_in": d.panel.eq("J-alt") & d.in_msg.eq(True),
            "J-alt_struct_only": d.panel.eq("J-alt") & d.in_msg.eq(True) & d.spec_msg.eq(False),
            "mem-E": d.panel.eq("mem-E"), "mem-O": d.panel.eq("mem-O")}


def delta(A, B, col, mask):
    """B − A の分子ごとの差 (両 arm で値のある分子、集合が同じことを確かめる)。"""
    a = A[mask(A)].set_index("mid")[col].dropna()
    b = B[mask(B)].set_index("mid")[col].dropna()
    assert set(a.index) == set(b.index), f"{col}: arm 間で分子の集合が違う ({len(a)} vs {len(b)})"
    b = b.reindex(a.index)
    m, (lo, hi) = paired_delta_ci(a.to_numpy(), b.to_numpy())
    return {"n": int(len(a)), "a": round(float(a.mean()), 4), "b": round(float(b.mean()), 4), "d": round(m, 4),
            "ci": [round(lo, 4), round(hi, 4)], "n_up": int((b > a).sum()), "n_down": int((b < a).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    tags = ap.parse_args().tags.split(",")
    meta = pd.read_parquet(P67 / "eval/cand_meta.parquet")
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    cand = {q: (g.smiles.tolist(), g.a_score.astype(float).tolist(), g.formula.tolist(), g.is_truth.tolist()) for q, g in c.groupby("qid")}
    mm = pd.read_parquet(ROOT / "data/processed/p003/mol_msg.parquet").set_index("qid")
    pm = {t: per_molecule(t, meta, cand, mm) for t in tags}
    EV.mkdir(parents=True, exist_ok=True)
    pd.concat(pm.values()).to_parquet(EV / "per_molecule.parquet", index=False)
    out = {"tags": tags, "levels": {}, "deltas": {}}
    for t, d in pm.items():
        for s in ("J", "JNa", "mem"):
            ds = d[d.set == s]
            for name, msk in layer_masks(ds).items():
                x = ds[msk]
                if len(x):
                    out["levels"].setdefault(t, {})[f"{s}:{name}"] = {"n": int(x.pair_b1.notna().sum()), "pair_b1": round(float(x.pair_b1.mean()), 4),
                                                                     "pair_all": round(float(x.pair_all.mean()), 4),
                                                                     "mrr": round(float(x.rr.mean()), 4) if x.rr.notna().any() else None}
    pairs = [("O", t) for t in tags if t != "O"] + [("F25_s1", "F25_s2"), ("F25_s1", "F25Na_s1")]
    for a, b in pairs:
        if a not in pm or b not in pm:
            continue
        res = {}
        for s in ("J", "JNa", "mem"):
            A, B = pm[a][pm[a].set == s], pm[b][pm[b].set == s]
            for name in layer_masks(A):
                msk = lambda d, n=name: layer_masks(d)[n]
                for col in ("pair_b1", "pair_all", "rr"):
                    if A[msk(A)][col].notna().sum() >= 10:
                        res[f"{s}:{name}:{col}"] = delta(A, B, col, msk)
        out["deltas"][f"{b}-{a}"] = res
    out["decoy_drop"] = decoy_drop(tags)
    if RULES.exists():
        out["verdict"] = verdict(out, json.load(open(RULES)))
    (EV / "judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"verdict": out.get("verdict", {}), "decoy_drop": out["decoy_drop"]}, ensure_ascii=False, indent=1))


def decoy_drop(tags):
    """学習中に守りで外した decoy (P67_DECOY_DROP) の数を arm ごとに。率の分母 = global_step × batch 16 × 生成数 20 (概算)。
    arm 間で率の差が 1% (= 0.01) を超えたら比較が崩れうるので flag を立てる (司令 10-15)。"""
    tr = ROOT / "experiments/evidence/p067-train"
    res = {}
    for t in tags:
        if t == "O":
            continue
        f, lg = tr / f"decoy_drop_{t}.tsv", tr / f"{t}_run2.json"
        n = sum(1 for _ in open(f)) if f.exists() else 0
        steps = json.load(open(lg)).get("global_step") if lg.exists() else None
        res[t] = {"n_drop": n, "global_step": steps, "rate_approx": (n / (steps * 16 * 20)) if steps else None}
    rates = [v["rate_approx"] for v in res.values() if v["rate_approx"] is not None]
    res["max_rate_gap"] = (max(rates) - min(rates)) if rates else None
    res["flag_gap_gt_1pct"] = bool(rates and max(rates) - min(rates) > 0.01)
    return res


def verdict(out, R):
    """rules.json の線で arm ごとの適格・選択を出す (§3.2)。"""
    D = out["deltas"]
    fl = D.get("F25_s2-F25_s1", {})
    floor = {k: abs(v["d"]) for k, v in fl.items()}
    res = {}
    for arm in R["arms"]:
        d = D.get(f"{arm}-O")
        if d is None:
            continue
        c1 = d["J:J-e180:pair_b1"]
        f1 = floor.get("J:J-e180:pair_b1", 0.0)
        c1_ok = c1["d"] >= R["c1_min"] and c1["d"] >= 2 * f1 and c1["ci"][0] > 0
        harm = {}
        for k in R["veto_keys"]:
            v = d.get(k)
            harm[k] = bool(v and v["d"] < R["veto_point"] and v["ci"][1] < 0)
        c3 = d["J:J-alt_msg_out:pair_b1"]
        if R["u2"] == "a":
            ok = c1_ok and not any(harm.values()) and c3["d"] >= 0
        else:
            ok = not any(harm.values()) and not (c3["ci"][1] < 0)
        res[arm] = {"c1": c1, "c1_floor": f1, "c1_ok": c1_ok, "veto_harm": harm, "c3": c3, "eligible": bool(ok)}
    el = [a for a, v in res.items() if v["eligible"]]
    choice = None
    if el:
        el.sort(key=lambda a: -res[a]["c3"]["d"])
        choice = el[0]
        f3 = floor.get("J:J-alt_msg_out:pair_b1", 0.0)
        if len(el) > 1 and abs(res[el[0]]["c3"]["d"] - res[el[1]]["c3"]["d"]) < f3 and "F50_s1" in el:
            choice = "F50_s1"
        if choice == "F25_s1" and floor.get("J:J-e180:pair_b1", 0) > 0.01:
            res["note_floor"] = "床 > 0.01: F25 を選ぶには F25b (F25_s2) も同じ条件が要る"
    return {"arms": res, "eligible": el, "choice": choice, "floor": floor}


if __name__ == "__main__":
    main()
