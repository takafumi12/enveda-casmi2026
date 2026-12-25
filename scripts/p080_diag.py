"""PROP-080 の素の表 (計算だけ、読みは scripts/p080_read.py)。**.venv_fwd 専用** (p075_diag の work = gl_runner の numba kernel)。CPU のみ。

PROP-075 の保存した公式 GLACIER の予測 (data/processed/p075/pred/{J,JNa}/) を、J-np の items_J の全分子 (197) に当てて
p075_diag と同じ表を作る。層 (MSG 外 / 内) は規則 experiments/evidence/p080-prereg/rules.json のとおり
p067/msg.parquet の train ∪ val の key で決める (p072_panel の in_msg_tv と同じ作り)。
検査: (1) B0 の spectrum 平均が gl_out の点と一致 (p075_diag.work の assert) (2) PROP-075 の J-np 27 分子の行が
data/processed/p075/diag/ の表と一致
出力: data/processed/p080/diag/{cand_spec,pairs,layers}.parquet
実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p080_diag.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p075_diag as D75  # noqa: E402

EVD = ROOT / "data/processed/p067/eval"
OUT = ROOT / "data/processed/p080/diag"
SPLIT = ROOT / "data/processed/splits/split_v2"
NP_TAU = 0.48


def layers():
    """J-np 250 分子の MSG 内外 (公式 GL の train ∪ val) と np の印。"""
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "np_score"])
    panels = pd.read_parquet(SPLIT / "panels.parquet", columns=["molecule_id", "panel", "group_id"])
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["fold", "key"])
    tv = set(msg[msg.fold.isin(["train", "val"])].key)
    assert len(tv) > 10000 and len(groups), "入力の読み込みに失敗"
    gk = groups.groupby("group_id").agg(keys=("metric_key", lambda s: set(s.dropna())), np=("np_score", "max"))
    gk["in_msg_tv"] = gk["keys"].map(lambda ks: bool(ks & tv))
    P = panels[panels.panel == "J-np"].join(gk[["in_msg_tv", "np"]], on="group_id")
    assert len(P) == 250, len(P)
    P["layer"] = np.where(P.in_msg_tv, "J-np_msg_in", "J-np_msg_out")
    P["np_ok"] = P.np >= NP_TAU
    p72 = pd.read_parquet(ROOT / "experiments/evidence/p072-panel/panel.parquet")
    u72 = set(p72[p72.panel == "J-np"].molecule_id)
    assert set(P[(P.layer == "J-np_msg_out") & P.np_ok].molecule_id) == u72, "p072 の J-np 未見 50 と合わない"
    return P.rename(columns={"molecule_id": "mid"})[["mid", "layer", "np_ok", "np"]].reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = layers()
    items = {it["mid"]: it for it in json.load(open(EVD / "items_J.json"))}
    items_na = {it["mid"][:-3]: it for it in json.load(open(EVD / "items_JNa.json"))}
    gl = json.load(open(ROOT / "data/processed/p075/pred/J/gl_out.json"))
    meta = pd.read_parquet(EVD / "cand_meta.parquet")
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {q: g for q, g in c.groupby("qid")}
    jobs = []
    for mid in L.mid:
        if mid not in items:
            continue
        g = meta[meta.mid == mid]
        cm = {"truth": g[g.role == "truth"].smiles.iloc[0], "b1": g[g.role == "b1"].smiles.tolist()}
        lst = lists.get(f"J-np:{mid}")
        groups = []
        if lst is not None:
            for _, gg in lst.groupby("formula", sort=False):
                if len(gg) >= 2:
                    groups.append(gg.smiles.tolist())
        jobs.append((mid, items[mid], items_na.get(mid), cm, groups, gl[mid]))
    print("分子", len(jobs), L[L.mid.isin(items)].layer.value_counts().to_dict(), flush=True)
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    rows, prow = [], []
    with ProcessPoolExecutor(nw, initializer=D75.init) as ex:
        for k, (r, p) in enumerate(ex.map(D75.work, jobs, chunksize=2)):
            rows += r; prow += p
            if k % 50 == 0:
                print(k, len(rows), len(prow), flush=True)
    lay = L.set_index("mid").layer
    cs = pd.DataFrame(rows); cs["layer"] = cs.mid.map(lay)
    pr = pd.DataFrame(prow); pr["layer"] = pr.mid.map(lay)
    assert len(cs) and len(pr), "表が空"
    assert cs.mid.nunique() == len(jobs), "点の付かない分子がある"

    # 照合: PROP-075 の J-np 27 の行と一致
    o_cs = pd.read_parquet(ROOT / "data/processed/p075/diag/cand_spec.parquet")
    o_pr = pd.read_parquet(ROOT / "data/processed/p075/diag/pairs.parquet")
    o_cs, o_pr = o_cs[o_cs.layer == "J-np_msg_unseen"], o_pr[o_pr.layer == "J-np_msg_unseen"]
    k_cs, k_pr = ["mid", "cand", "adset", "j"], ["ctx", "mid", "a", "b"]
    a = cs[cs.mid.isin(o_cs.mid)].set_index(k_cs).sort_index()
    b = o_cs.set_index(k_cs).sort_index()
    assert a.index.equals(b.index), "cand_spec の行が p075 とずれる"
    for v in ["B0", "V2a", "V2b", "V3a", "V3b"]:
        assert np.allclose(a[v], b[v], equal_nan=True, atol=1e-12), v
    a = pr[pr.mid.isin(o_pr.mid)].set_index(k_pr).sort_index()
    b = o_pr.set_index(k_pr).sort_index()
    assert a.index.equals(b.index), "pairs の行が p075 とずれる"
    for v in ["pp_sim", "v1a_d", "v1b_d"]:
        assert np.allclose(a[v], b[v], equal_nan=True, atol=1e-12), v

    cs.to_parquet(OUT / "cand_spec.parquet", index=False)
    pr.to_parquet(OUT / "pairs.parquet", index=False)
    L.to_parquet(OUT / "layers.parquet", index=False)
    info = {"mol": len(jobs), "by_layer": L[L.mid.isin(items)].layer.value_counts().to_dict(),
            "cand_spec_rows": len(cs), "pairs_rows": len(pr), "pairs_by_ctx": pr.ctx.value_counts().to_dict(),
            "b0_matches_gl_out": True, "p075_27_rows_match": int(o_cs.mid.nunique())}
    ev = ROOT / "experiments/evidence/p080-gate"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "diag_tables.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(info)


if __name__ == "__main__":
    main()
