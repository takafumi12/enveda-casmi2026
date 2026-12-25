"""PROP-080 の読み (規則 = experiments/evidence/p080-prereg/rules.json、ledger p080-prereg)。.venv で動かす。

入力: data/processed/p080/diag/{cand_spec,pairs,layers}.parquet (scripts/p080_diag.py)、p067 の cand_meta、p003 の cand_table
出力: experiments/evidence/p080-gate/{read.json,per_molecule.parquet}
検査: B0 の pair が p067 の O と一致 / PROP-075 の J-np 27 の損の割合 (0.90・0.80) を再現
実行: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p080_read.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p075_read import Scores, ci_mean, pair_table, r4  # noqa: E402

D = ROOT / "data/processed/p080/diag"
EV = ROOT / "experiments/evidence/p080-gate"
RULES = json.load(open(ROOT / "experiments/evidence/p080-prereg/rules.json"))
THS = (0.90, 0.80)
OUT_L, IN_L = "J-np_msg_out", "J-np_msg_in"


def list_table(sc, pairs, mids):
    """list の文脈の対: (正解, A v2 上位 25 の中の正解と同じ式の候補) で両方に B0 の点がある。損 = 競合 ≥ 正解。"""
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank & (c.panel == "J-np")].sort_values(["qid", "a_pos"])
    c["mid"] = c.qid.str.split(":", n=1).str[1]
    pr = pairs[pairs.ctx == "rr"].set_index(["mid", "a", "b"]).pp_sim
    out = []
    for mid, g in c[c.mid.isin(mids)].groupby("mid"):
        t = g[g.is_truth]
        if not len(t) or mid not in sc.spec:
            continue
        ts, tf = t.smiles.iloc[0], t.formula.iloc[0]
        comp = [s for s in dict.fromkeys(g[(g.formula == tf) & ~g.is_truth].smiles) if s != ts]
        if not comp:
            continue
        s = sc.get("B0", mid, [ts] + comp)
        if not np.isfinite(s[0]):
            continue
        for k, b in enumerate(comp, start=1):
            if not np.isfinite(s[k]):
                continue
            pp = pr.get((mid, ts, b), pr.get((mid, b, ts), np.nan))
            out.append({"mid": mid, "b": b, "pp_sim": pp, "B0": float(s[0] > s[k])})
    return pd.DataFrame(out)


def share(x, th):
    """B0 の損のうち pp_sim ≥ th の対に乗る割合 (p075_read の diag1 と同じ式・bootstrap)。"""
    if x.mid.nunique() == 0:
        return {"n_mol": 0}
    near = x.pp_sim >= th
    mol = x.assign(near=near, lost=1 - x.B0)
    g = mol.groupby("mid")
    loss = g.lost.mean()
    loss_near = g.apply(lambda d: (d.lost * d.near).sum() / len(d), include_groups=False)
    acc_near = mol[mol.near].groupby("mid").B0.mean()
    acc_diff = mol[~mol.near].groupby("mid").B0.mean()
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        s = rng.choice(len(loss), len(loss))
        bs.append(loss_near.iloc[s].sum() / max(loss.iloc[s].sum(), 1e-12))
    sh = loss_near.sum() / loss.sum() if loss.sum() > 0 else np.nan
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    n = int(x.mid.nunique())
    typ = "判別できない (n 不足)" if n < 10 else ("A1 寄り" if lo >= 0.5 else "A2 寄り" if hi < 0.5 else "判別できない")
    return {"n_mol": n, "n_pair": int(len(x)), "pair_frac_near": r4(near.mean()),
            "acc_near": ci_mean(acc_near) if len(acc_near) else None, "acc_diff": ci_mean(acc_diff) if len(acc_diff) else None,
            "acc_all": ci_mean(g.B0.mean()), "loss_total": r4(loss.mean()), "loss_on_near": r4(loss_near.mean()),
            "share": r4(sh), "share_ci": [r4(lo), r4(hi)], "type": typ}


def describe(x):
    return {"n_mol": int(x.mid.nunique()), "n_pair": int(len(x)),
            "pp_sim_deciles": [r4(q) for q in np.nanquantile(x.pp_sim, np.linspace(0, 1, 11))] if len(x) else None,
            **{f"th{th}": share(x, th) for th in THS}}


def main():
    cs = pd.read_parquet(D / "cand_spec.parquet")
    pairs = pd.read_parquet(D / "pairs.parquet")
    L = pd.read_parquet(D / "layers.parquet").set_index("mid")
    meta = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    meta = meta[meta.mid.isin(cs.mid.unique())]
    sc = Scores(cs)
    res = {"rules": "experiments/evidence/p080-prereg/rules.json"}

    pt = pair_table(sc, pairs, meta)
    pt["layer"] = pt.mid.map(L.layer)
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule.parquet")
    pm = pm[(pm.tag == "O") & (pm.set == "J")].set_index("mid")
    acc0 = pt.groupby("mid").B0.mean()
    ref = pm.pair_b1.reindex(acc0.index)
    assert ref.notna().all() and np.allclose(acc0, ref, atol=1e-12), "B0 の pair が p067 の O とずれる"
    lt = list_table(sc, pairs, set(cs.mid))
    lt["layer"] = lt.mid.map(L.layer)
    assert len(lt), "list の対が 0"

    # 照合: PROP-075 の J-np 27 (np ≥ 0.48 の MSG 外) の値
    o = json.load(open(ROOT / "experiments/evidence/p075-diag/read.json"))["diag1"]["sub_all"]
    u27 = set(L[(L.layer == OUT_L) & L.np_ok].index)
    for th, key in ((0.90, "th0.9"), (0.80, "th0.8")):
        s = share(pt[pt.mid.isin(u27)], th)
        assert s["n_mol"] == o["n_mol"] and abs(s["share"] - o[key]["share_loss_on_near"]) < 1e-4 \
            and s["share_ci"] == o[key]["share_ci"], f"p075 の J-np 27 を再現しない ({th})"
    res["check"] = {"pair_matches_p067_O": int(len(acc0)), "p075_jnp27_share_reproduced": True}

    res["cells"] = {}
    for lay in (OUT_L, IN_L):
        res["cells"][lay] = {"pair": describe(pt[pt.layer == lay]), "list": describe(lt[lt.layer == lay])}
    res["cells"]["J-np_msg_out_np_lt_0.48_only"] = {"pair": describe(pt[(pt.layer == OUT_L) & ~pt.mid.isin(u27)])}

    main_t = res["cells"][OUT_L]["pair"]["th0.9"]["type"]
    list_t = res["cells"][OUT_L]["list"]["th0.9"]["type"]
    opp = {"A1 寄り": "A2 寄り", "A2 寄り": "A1 寄り"}
    concl = "判別できない (文脈で割れる)" if opp.get(main_t) == list_t else main_t
    notes = [f"{ctx} の 0.80 は {res['cells'][OUT_L][ctx]['th0.8']['type']} (0.90 と違う → 閾値に依存)"
             for ctx in ("pair", "list") if res["cells"][OUT_L][ctx]["th0.8"]["type"] != res["cells"][OUT_L][ctx]["th0.9"]["type"]]
    dec = {"A2 寄り": "判別器の PROP を起こす価値あり (学習で上がるかは別の問い)", "A1 寄り": "判別器は起こさない"}.get(
        concl, "判別器を起こす理由にも止める理由にもならない (司令の判断へ)")
    res["verdict"] = {"main_cell": main_t, "list_cell": list_t, "conclusion": concl, "threshold_notes": notes, "decision": dec}

    EV.mkdir(parents=True, exist_ok=True)
    (EV / "read.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    per = []
    for ctx, x in (("pair", pt), ("list", lt)):
        g = x.assign(lost=1 - x.B0, near90=x.pp_sim >= 0.90, near80=x.pp_sim >= 0.80).groupby("mid")
        d = pd.DataFrame({"n_pair": g.size(), "acc": g.B0.mean(), "loss": g.lost.mean(),
                          "loss_near90": g.apply(lambda d: (d.lost * d.near90).mean(), include_groups=False),
                          "loss_near80": g.apply(lambda d: (d.lost * d.near80).mean(), include_groups=False),
                          "pp_sim_max": g.pp_sim.max()})
        per.append(d.add_prefix(f"{ctx}_"))
    pd.concat(per, axis=1).join(L).to_parquet(EV / "per_molecule.parquet")
    brief = {lay: {ctx: {f"th{th}": {k: res["cells"][lay][ctx][f"th{th}"].get(k) for k in ("n_mol", "share", "share_ci", "type")}
                         for th in THS} for ctx in ("pair", "list")} for lay in (OUT_L, IN_L)}
    print(json.dumps({"check": res["check"], "brief": brief, "verdict": res["verdict"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
