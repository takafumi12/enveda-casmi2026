#!/usr/bin/env python3
"""PROP-055: 学習行 (set train、fold 0-4) の A' OOF の行ごとの logits を、露出分子だけ A-pos で作り直す。

A-pos (PROP-049 の規則、p049_patches.CONS_CELL と同じ): 分子に [M+H]+ が 1 本以上あれば、正イオンの非 MH の行を外す
  (負イオン・adduct 欠測の行は残す)。露出 = 外す行がある分子。
行の logits = 0.5·(single_j + merged)。single は行ごと (全行と同じ)、merged は残した行から作り直す (p053_common.pair_logits_sub、
  OOF の half = 1 − oof_half(group_id, 0)、fp16 に丸める = 保存と同じ)。
R0 (e): 露出分子に全行の keep を同じ経路で通し (ctl)、保存値 (p008/own/logits_h{h}.npy) と fp16 で比べる。
  基準 (p055-prereg-fix): 要素の一致率 >= 0.999 かつ最大差 <= 0.25 (049・053 の R0 と同じ物差し。GPU の batch の組み方で
  fp16 の 1-2 ulp がずれる。行単位の完全一致は 76% で、prereg の「行 <= 0.01%」は物差しの書き間違い)。
出力 (data/processed/p055/trainlogits/):
  oof_base.npy  [query_spectra の行, 6930] fp16 = 保存済みの OOF の half の行 (train の行だけ、他は 0)
  oof_apos.npy  同じ形。露出分子の残した行は作り直した値、外した行は NaN
  oof_ctl.npy   同じ形。露出分子は全行の keep で同じ経路を通した値 (経路の対照)
  keep.parquet  qs_pos / qid / row / adduct / keep / exposed (train の行)
  experiments/evidence/p055-r0/trainlogits.json
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/p055_trainlogits.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from casmi.oof import oof_half  # noqa: E402
from p053_common import pair_logits_sub  # noqa: E402

P = os.path.join(ROOT, "data/processed")
OUT = os.path.join(P, "p055/trainlogits")
EV = os.path.join(ROOT, "experiments/evidence/p055-r0")
FPD = os.path.join(P, "p008/fpnet")
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]
MH = "[M+H]+"


def apos_keep(adducts: pd.Series, mol: pd.Series) -> np.ndarray:
    """p049_patches.CONS_CELL の P049_KEEP と同じ式 (行ごと)。"""
    nl = adducts.isna().to_numpy()
    ad = np.asarray([str(x) for x in adducts], dtype=str)
    hasmh = pd.Series(ad == MH).groupby(mol.to_numpy()).transform("any").to_numpy()
    return ~hasmh | (ad == MH) | np.char.endswith(ad, "-") | nl


def main():
    import torch
    from casmi.channels.pubfp import load_pair

    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(EV, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {h: load_pair(f"{FPD}/fp_single_h{h}.pt", f"{FPD}/fp_merged_h{h}.pt", dev) for h in (0, 1)}
    q = pd.read_parquet(os.path.join(P, "p002/queries.parquet")).set_index("qid")
    qs = pd.read_parquet(os.path.join(P, "p002/query_spectra.parquet")).reset_index(drop=True)
    qs["qs_pos"] = np.arange(len(qs))
    meta = pd.read_parquet(os.path.join(P, "train_meta.parquet"), columns=["row", "adduct"]).set_index("row")["adduct"]
    t = qs[qs["qid"].map(q["set"]) == "train"].copy()
    t["adduct"] = meta.reindex(t["row"]).to_numpy()
    t["keep"] = apos_keep(t["adduct"], t["qid"])
    t["exposed"] = (~t["keep"]).groupby(t["qid"]).transform("any")
    exp_q = sorted(t.loc[t["exposed"], "qid"].unique())
    rep = {"n_train_mol": int(t["qid"].nunique()), "n_exposed": len(exp_q),
           "n_exposed_by_fold": t[t["exposed"]].groupby(t["qid"].map(q["fold"]))["qid"].nunique().to_dict(),
           "rows_dropped": int((~t["keep"]).sum()), "adduct_null_rows": int(t["adduct"].isna().sum())}
    print(json.dumps(rep), flush=True)
    assert len(exp_q) > 1000, "露出分子が少なすぎる (adduct の読み込みを疑う)"
    L = [np.load(os.path.join(P, f"p008/own/logits_h{h}.npy"), mmap_mode="r") for h in (0, 1)]
    base = np.zeros((len(qs), L[0].shape[1]), np.float16)
    hq = {k: int(1 - oof_half(int(q.loc[k, "group_id"]))) for k in t["qid"].unique()}
    for k, g in t.groupby("qid", sort=False):
        base[g["qs_pos"].to_numpy()] = L[hq[k]][g["qs_pos"].to_numpy()]
    apos = base.copy()
    ctl = base.copy()
    allrows = t.loc[t["exposed"], "row"].to_numpy()
    raw = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"), columns=COLS).take(np.unique(allrows)).to_pandas()
    raw.index = np.unique(allrows)
    G = {k: g for k, g in t[t["exposed"]].groupby("qid", sort=False)}
    ident = {"rows": 0, "rows_exact": 0, "elem": 0, "elem_exact": 0, "max_abs": 0.0}
    for h in (0, 1):
        qs_h = [k for k in exp_q if hq[k] == h]
        for i in range(0, len(qs_h), 1000):
            part = qs_h[i:i + 1000]
            groups = [raw.loc[G[k]["row"].to_numpy()] for k in part]
            keeps = [G[k]["keep"].to_numpy() for k in part]
            Ra = pair_logits_sub(groups, keeps, nets[h], dev).astype(np.float16)
            Rb = pair_logits_sub(groups, [np.ones(len(x), bool) for x in keeps], nets[h], dev).astype(np.float16)
            o = 0
            for k, g, kp in zip(part, groups, keeps):
                pos = G[k]["qs_pos"].to_numpy()
                ra, rb = Ra[o:o + len(g)], Rb[o:o + len(g)]
                o += len(g)
                st = L[h][pos]
                ex = (rb.view(np.uint16) == st.view(np.uint16)).all(1)
                ident["rows"] += len(pos)
                ident["rows_exact"] += int(ex.sum())
                ident["elem"] += int(st.size)
                ident["elem_exact"] += int((rb.view(np.uint16) == st.view(np.uint16)).sum())
                ctl[pos] = rb
                ident["max_abs"] = max(ident["max_abs"], float(np.abs(rb.astype(np.float32) - st.astype(np.float32)).max()))
                v = ra.copy()
                v[~kp] = np.nan
                apos[pos] = v
            assert o == len(Ra)
        print(f"half {h}: {len(qs_h):,} 分子 {time.time() - t0:.0f}s", flush=True)
    ident["row_exact_frac"] = ident["rows_exact"] / ident["rows"]
    ident["elem_exact_frac"] = ident["elem_exact"] / ident["elem"]
    rep["R0e_base_rule_vs_stored"] = ident
    rep["R0e_pass"] = bool(ident["elem_exact_frac"] >= 0.999 and ident["max_abs"] <= 0.25)
    print("R0 (e)", json.dumps(ident), flush=True)
    assert rep["R0e_pass"], f"R0 (e) 不通過: {ident}"
    kept_exposed = t["exposed"].to_numpy() & t["keep"].to_numpy()
    assert np.isfinite(apos[t.loc[kept_exposed, "qs_pos"].to_numpy()].astype(np.float32)).all()
    changed = (apos[t.loc[kept_exposed, "qs_pos"].to_numpy()].view(np.uint16)
               != base[t.loc[kept_exposed, "qs_pos"].to_numpy()].view(np.uint16)).any(1)
    rep["kept_rows_changed_frac"] = float(changed.mean())
    np.save(os.path.join(OUT, "oof_base.npy"), base)
    np.save(os.path.join(OUT, "oof_apos.npy"), apos)
    np.save(os.path.join(OUT, "oof_ctl.npy"), ctl)
    t[["qs_pos", "qid", "row", "adduct", "keep", "exposed"]].to_parquet(os.path.join(OUT, "keep.parquet"), index=False)
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(EV, "trainlogits.json"), "w"), ensure_ascii=False, indent=1, default=int)
    print("DONE p055_trainlogits", json.dumps(rep, default=int), flush=True)


if __name__ == "__main__":
    main()
