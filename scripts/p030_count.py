#!/usr/bin/env python3
"""PROP-030 (b)(c): fold-safe FPNet (dmitriigluzdov) の hold / np を手元の key・group で引き直し、物差しの候補 Y ごとに分子数と MDE を出す。

- key の一致: split.parquet の key (作者の環境) と手元の metric_key (rdkit 2026.3.3、label_keys) を inchikey14 で突き合わせる
- またぎ: split_v2 の union-find group のうち、hold/np の inchikey14 と、split に無い (= fold-safe FPNet が学習した) train の
  inchikey14 を両方含むもの。またぎの group は Y から除く
- Y ①-⑥ (PROP-030 §3)。分子 = group。test の 10 adduct の spectrum (base peak ≥ 1000 か欠測、公開 NB の build_validation と同じ) を持つものだけ
- MDE: 既存の paired 差 3 本 (p028-g0/nmin.txt と同じ strata json) を Y の n に復元抽出して gate_power.power で通過確率を出す

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p030_count.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gate_power import power  # noqa: E402

OUT = ROOT / "experiments/evidence/p030-g0"
FSF = ROOT / "data/external/fold-safe-fpnet"
POOL = ROOT / "data/external/pub420/ds/casmi26-v2-pool"
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
SD_SRC = [("p020-r1-vs-f100", "J-alt"), ("info-channel-ablation-nomf", "J-alt"), ("info-channel-ablation-nomf", "J-np")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = pd.read_parquet(FSF / "split.parquet")
    assert len(sp) == 55_367 and set(sp.fold) == {"hold", "np"}, "split.parquet の形が README と違う"

    tm = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                         columns=["row", "ingest_lib", "normalized_smiles", "inchikey14", "instrument_type", "adduct",
                                  "base_peak_intensity"])
    rows = pd.read_parquet(ROOT / "data/processed/splits/split_v2/rows.parquet", columns=["row", "group_id", "label_conflict"])
    tm = tm.merge(rows, on="row", how="left", validate="one_to_one")
    assert tm.group_id.notna().all(), "group の無い train 行がある"
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                        columns=["normalized_smiles", "metric_key", "group_id", "fold", "j_layer"])
    tm = tm.merge(g[["normalized_smiles", "metric_key"]], on="normalized_smiles", how="left", validate="many_to_one")
    assert tm.metric_key.notna().mean() > 0.99, "metric_key の引けない行が多すぎる"

    # ① key の一致 (inchikey14 単位で手元の key 集合に作者の key が入るか)
    ik_keys = tm.groupby("inchikey14").metric_key.agg(lambda s: set(s.dropna()))
    sp["in_train"] = sp.inchikey14.isin(ik_keys.index)
    sp["key_match"] = [k in ik_keys.get(i, set()) for i, k in zip(sp.inchikey14, sp.key)]
    key_stats = dict(n_split=len(sp), n_in_train=int(sp.in_train.sum()), key_match=int(sp.key_match.sum()),
                     key_match_rate=float(sp.key_match.mean()))
    print("key の一致:", key_stats, flush=True)

    # ② またぎ (group 単位)
    fold_of = dict(zip(sp.inchikey14, sp.fold))
    tm["sfold"] = tm.inchikey14.map(fold_of).fillna("train")
    gf = tm.groupby("group_id").sfold.agg(lambda s: frozenset(s))
    held = gf[gf.map(lambda s: bool(s & {"hold", "np"}))]
    cross = held[held.map(lambda s: "train" in s)]
    both = held[held.map(lambda s: {"hold", "np"} <= s)]
    gfold = held.map(lambda s: "np" if "np" in s else "hold")
    cross_stats = dict(n_held_groups=len(held), n_cross_groups=len(cross), cross_rate=len(cross) / len(held),
                       n_hold_np_both=len(both))
    print("またぎ:", cross_stats, flush=True)

    # 分子 (group) ごとの属性
    q = tm[tm.adduct.isin(TEST_ADDUCTS) & (tm.base_peak_intensity.isna() | (tm.base_peak_intensity >= 1000))
           & ~tm.label_conflict.astype(bool)]
    per = q.groupby("group_id").agg(n_spec=("row", "size"),
                                    n_tims=("instrument_type", lambda s: int(s.astype(str).str.contains("timsTOF", case=False).sum())),
                                    n_lib=("ingest_lib", "nunique"))
    gm = pd.DataFrame({"sfold": gfold})
    gm["cross"] = gm.index.isin(cross.index)
    gm = gm.join(per, how="left").fillna({"n_spec": 0, "n_tims": 0, "n_lib": 0})

    # NP カタログ (公開 NB の fold0_np と同じ: pool の key で pool_np > 0、作者の key で照合)
    pm = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "pid"])
    npf = np.load(FSF / "popprior/pool_np.npy")
    assert len(npf) >= pm.pid.max() + 1 and (npf > 0).sum() > 10_000, "pool_np.npy の形が想定外"
    nat = set(pm.key.values[npf[pm.pid.values] > 0])
    ik_nat = set(sp.inchikey14[sp.key.isin(nat)])
    msg = set(pd.read_parquet(ROOT / "data/processed/p003/msg_keys.parquet").key.dropna())
    assert len(msg) > 25_000
    g_nat = tm[tm.inchikey14.isin(ik_nat)].groupby("group_id").size().index
    g_msg = tm[tm.metric_key.isin(msg)].groupby("group_id").size().index
    gm["nat"] = gm.index.isin(g_nat)
    gm["msg"] = gm.index.isin(g_msg)
    pan = pd.read_parquet(ROOT / "data/processed/splits/split_v2/panels.parquet", columns=["panel", "group_id"])
    for p in ["J-alt", "J-np", "J-e180"]:
        gm[p] = gm.index.isin(set(pan.group_id[pan.panel == p]))
    gm["our_fold"] = g.drop_duplicates("group_id").set_index("group_id").fold.reindex(gm.index).values
    gm.to_parquet(OUT / "held_groups.parquet")

    ok = ~gm.cross & (gm.n_spec > 0)
    H, N = gm.sfold == "hold", gm.sfold == "np"
    Y = {"Y1 hold∩NPカタログ": H & gm.nat, "Y2 hold 全体": H, "Y3 hold∩J-alt": H & gm["J-alt"], "Y4 np": N,
         "Y4' np∩J-np": N & gm["J-np"], "Y5 hold∖MSG": H & ~gm.msg, "Y6 hold∩NPカタログ∖MSG": H & gm.nat & ~gm.msg,
         "(参考) hold∩J-np": H & gm["J-np"], "(参考) hold∩J-e180": H & gm["J-e180"]}
    ytab = []
    for name, m in Y.items():
        s = gm[m & ok]
        ytab.append(dict(Y=name, n_all=int(m.sum()), n_cross_removed=int((m & gm.cross).sum()), n_mol=len(s),
                         n_with_tims=int((s.n_tims > 0).sum()), spec_median=float(s.n_spec.median()) if len(s) else None,
                         spec_p90=float(s.n_spec.quantile(0.9)) if len(s) else None, n_in_msg=int(s.msg.sum())))
    ytab = pd.DataFrame(ytab)
    print(ytab.to_string(index=False), flush=True)

    # J 側から見た重なり (自前 J の何割が hold/np か)
    jt = []
    for p in ["J-alt", "J-np", "J-e180"]:
        ids = set(pan.group_id[pan.panel == p])
        sub = gm[gm.index.isin(ids)]
        jt.append(dict(panel=p, n_panel=len(ids), in_hold=int((sub.sfold == "hold").sum()), in_np=int((sub.sfold == "np").sum()),
                       cross=int(sub.cross.sum())))
    jt = pd.DataFrame(jt)
    print(jt.to_string(index=False), flush=True)

    # (c) MDE: 既存の paired 差 3 本を Y の n に復元抽出して通過確率
    rng = np.random.default_rng(0)
    sds, mde = {}, []
    for src, panel in SD_SRC:
        d = np.asarray(json.load(open(ROOT / f"experiments/strata/{src}.json"))["panels"][panel]["mol"]["d"], float)
        sd = float(d.std(ddof=1))
        sds[f"{src}/{panel}"] = sd
        for r in ytab.itertuples():
            if r.n_mol < 10:
                continue
            for delta in (0.010, 0.03):
                dn = rng.choice(d, r.n_mol, replace=True)
                pw = power(dn, delta, n_sim=2000, seed=1)
                mde.append(dict(Y=r.Y, n=r.n_mol, sd_src=f"{src}/{panel}", sd=sd, delta=delta, pass_prob=pw["pass_prob"],
                                mde_80=2.8 * sd / np.sqrt(r.n_mol)))
    mde = pd.DataFrame(mde)
    sd_max = max(sds.values())
    nmin = {f"{dl:+.3f}": int(np.ceil(7.84 * sd_max ** 2 / dl ** 2)) for dl in (0.010, 0.03)}
    print("sd:", sds, " n_min(最大 sd):", nmin, flush=True)
    print(mde[mde.sd == sd_max].to_string(index=False), flush=True)

    ytab.to_csv(OUT / "y_counts.csv", index=False)
    jt.to_csv(OUT / "j_overlap.csv", index=False)
    mde.to_csv(OUT / "mde.csv", index=False)
    json.dump(dict(key=key_stats, cross=cross_stats, sd=sds, sd_max=sd_max, n_min_sdmax=nmin,
                   y=ytab.to_dict("records"), j=jt.to_dict("records")),
              open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
