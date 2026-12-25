"""PROP-133 改訂 10 (設計レビュー 9 巡目 S5・n2): K7 の門 (正解の知名度 log pop・分子量) を承認の前に数える (CPU、数分)。

K7 は正解の属性だけを比べ、評価の値 (順位・点) を見ない。EV1・守りの正解は比べる相手に使わない (E6)。ただし向きの基準の
旧規則 (E180 の C2b の正解から遠い側) を数えるため、E180 の正解の分布だけは記録として並べる (守りの点は見ない)。

- pr (pool から外す C2b の材料) = roles_v1 の HOLDX の構造ごとの側で COCONUT に居る構造 (C2a の材料と同じ 2,297)。
  使える問いは PubChem から届く物だけなので in_pubchem で絞る (特徴は未作成。A の集合に入るかは段 0 の K2 で)
- H の器の C2b = HOLDX の構造ごとの側で COCONUT に居ない天然物型 (enveda-180 を除く 3,518) ∧ in_pubchem、
  FC1 の案 (i) の候補 (`l_v3_counts.py` のフィルタ、71 の上限 80) を除き、H の C2b の正解 (h の正解で COCONUT に居ない) を足す
- 門: 2 標本 KS (各 α 0.025) を log pop と分子量で。向きの条件は (旧) KS(pr, E180) > KS(H の器, E180) と (新) 無し の 2 通り
- 記録: 重原子数・NP_Score の KS、各分布の分位、PubChem に居る割合

出力: experiments/evidence/p133-k7pre/k7_pre.json (数と分布の要約だけ。key・SMILES は書かない)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/o_k7_pre.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.stats import ks_2samp

from casmi.popularity import PopLookup
from casmi.pubchem import PubChemIndex

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/p133-k7pre"
A_GATE = 0.025


def ks_crit(alpha, n1, n2):
    return float(np.sqrt(-0.5 * np.log(alpha / 2)) * np.sqrt((n1 + n2) / (n1 * n2)))


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {k: round(float(np.quantile(x, v)), 3) for k, v in (("q10", .1), ("q25", .25), ("q50", .5), ("q75", .75), ("q90", .9))} | {"mean": round(float(x.mean()), 3), "n": int(len(x))}


def props(smis, pl):
    mw, nh = [], []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None, "SMILES の読み込み失敗"
        mw.append(Descriptors.MolWt(m))
        nh.append(m.GetNumHeavyAtoms())
    pop = pl.many(list(smis))
    return np.array(mw), np.array(nh), pop


def main() -> None:
    s = pd.read_parquet(P / "splits/roles_v1/structs.parquet")
    hx = s[(s.role == "sim") & (s.source != "h")]
    assert len(hx) == 9250, len(hx)
    st = hx[hx.holdout == "struct"]
    pr_all = st[(st.in_coco == True) & (st.source != "holdx_e180")]  # noqa: E712
    assert len(pr_all) == 2297, len(pr_all)
    # FC1 の案 (i) の候補 (l_v3_counts.py と同じフィルタ = 71 の上限 80)
    fc1c = st[(st.ht == True) & (st.ht_win == True) & (st.in_msg != True) & (st.in_coco == False) & (st.in_pubchem == True)]  # noqa: E712
    hb_all = st[(st.in_coco == False) & (st.source.isin(["holdx_np1", "holdx_np2"]))]  # noqa: E712
    assert len(hb_all) == 3518, len(hb_all)
    hb_hx = hb_all[~hb_all.index.isin(fc1c.index) & (hb_all.in_pubchem == True)]  # noqa: E712
    # H の C2b の正解: h の正解の key で COCONUT に居ない物
    h = pd.read_parquet(P / "p134/feat/h.parquet", columns=["molecule_id", "key", "y"])
    hk = set(h[h.y == 1].key)
    hs = s[(s.source == "h") & s.key.isin(hk) & (s.in_coco == False)]  # noqa: E712
    assert len(hs) > 150, len(hs)
    # E180 の守りの正解 (向きの旧規則の基準、記録だけ)
    ek = set()
    for f in ("e180_400", "e180_rest1172"):
        e = pd.read_parquet(P / f"p134/feat/{f}.parquet", columns=["key", "y", "smiles"])
        ek |= set(e[e.y == 1].key)
        esm = e[e.y == 1].drop_duplicates("key").set_index("key").smiles if f == "e180_400" else pd.concat([esm, e[e.y == 1].drop_duplicates("key").set_index("key").smiles])
    esm = esm[~esm.index.duplicated()]
    assert len(esm) > 100, len(esm)

    pl = PopLookup(PubChemIndex(P / "pubchem_idx"), np.load(P / "pubchem_pop/pop.npy", mmap_mode="r"))
    # roles_v1 の in_pubchem は COCONUT に居る構造で未計算 (NaN) なので、pr は PubChem の照合 (PopLookup が引けた物) で絞る
    pp = pl.many(pr_all.smiles_orig.tolist())
    pr = pr_all[np.isfinite(pp)]
    assert len(pr) > 100, len(pr)
    sets = {
        "pr": pr.smiles_orig.tolist(),
        "hbox": hb_hx.smiles_orig.tolist() + hs.smiles_orig.tolist(),
        "e180": esm.tolist(),
    }
    npsc = {"pr": pr.np_score.values, "hbox": np.r_[hb_hx.np_score.values, hs.np_score.values]}
    feat = {}
    for k, smis in sets.items():
        mw, nh, pop = props(smis, pl)
        feat[k] = dict(mw=mw, nh=nh, pop_raw=pop, pop=np.nan_to_num(pop, nan=0.0))
        print(k, len(smis), "pubchem hit", float(np.isfinite(pop).mean()))
    out = {"n": {"pr_all_coco_struct": int(len(pr_all)), "pr_in_pubchem_by_lookup": int(len(pr)), "hbox_holdx_all": int(len(hb_all)),
                 "fc1_option_i_filter": int(len(fc1c)), "hbox_holdx_used": int(len(hb_hx)), "hbox_h_c2b": int(len(hs)),
                 "hbox_total": int(len(sets["hbox"])), "e180_truth": int(len(sets["e180"]))},
           "pop_hit_frac": {k: round(float(np.isfinite(v["pop_raw"]).mean()), 3) for k, v in feat.items()},
           "note": "pr は試す構造 (in_pubchem で絞った物)。使える問いは A の集合に入る物で、段 0 の K2 の後に同じ式で数え直す。pop の NaN (PubChem で引けない) は 0"}
    n1, n2 = len(sets["pr"]), len(sets["hbox"])
    crit = ks_crit(A_GATE, n1, n2)
    gates = {}
    for var in ("pop", "mw", "nh"):
        a, b, e = feat["pr"][var], feat["hbox"][var], feat["e180"][var]
        d_pr_h = ks_2samp(a, b)
        d_pr_e = ks_2samp(a, e).statistic
        d_h_e = ks_2samp(b, e).statistic
        over = bool(d_pr_h.statistic > crit)
        gates[var] = dict(gate=var in ("pop", "mw"), D_pr_hbox=round(float(d_pr_h.statistic), 4), p=float(f"{d_pr_h.pvalue:.3g}"),
                          crit_a0025=round(crit, 4), over_line=over,
                          D_pr_e180=round(float(d_pr_e), 4), D_hbox_e180=round(float(d_h_e), 4),
                          dir_old_far_from_e180=bool(d_pr_e > d_h_e),
                          fire_old=bool(over and d_pr_e > d_h_e), fire_new_no_dir=over,
                          median_pr=round(float(np.median(a)), 3), median_hbox=round(float(np.median(b)), 3), median_e180=round(float(np.median(e)), 3),
                          q_pr=q(a), q_hbox=q(b), q_e180=q(e))
    d = ks_2samp(npsc["pr"], npsc["hbox"])
    gates["np_score"] = dict(gate=False, D_pr_hbox=round(float(d.statistic), 4), median_pr=round(float(np.median(npsc["pr"])), 3),
                             median_hbox=round(float(np.median(npsc["hbox"])), 3))
    out["gates"] = gates
    out["fire_any_old"] = bool(gates["pop"]["fire_old"] or gates["mw"]["fire_old"])
    out["fire_any_new"] = bool(gates["pop"]["fire_new_no_dir"] or gates["mw"]["fire_new_no_dir"])
    # 使える問いの数で線がどう動くか (n2 の指摘): pr 500〜1,000 × H の器 1,600〜2,300
    out["crit_by_usable_n"] = {f"npr{a}_nref{b}": round(ks_crit(A_GATE, a, b), 4) for a in (500, 1000) for b in (1600, 2300)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "k7_pre.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
