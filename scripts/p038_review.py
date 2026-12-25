#!/usr/bin/env python3
"""PROP-038 考察レビュー (C-B1・C-B2・C-R1・C-R3) の追加の数字。判定 (p038-g0) は変えない。

1. ライブラリ別の学習行数 (Data(half=-1) の fold 0-4、うち DreaMS を付けられる行)
2. F_s7 (single+merged の対) の val hard-neg top-1 を **D と同じ val 2,048 本・同じ decoy** で測る / F と D の logit sd (J の query 行)
3. 前処理の parity: 原典 SpectrumPreprocessor の __call__ と su の 4 関数 (data/external/dreams/DreaMS から ast で抜き出して exec) vs 自前 preprocess
4. 仮説 B (D の学習不足): D1 1 epoch (d1s0) と 2 epoch (d1s0_e2) の D 単独・融合の差を panel ごとに
5. 仮説 C (NP 化学): J-alt・J-e180 を np_score の J-alt 三分位 (strata_v1_edges) で層別した融合の差・D 単独の差
6. J-np の伸びの広がり (上がった/下がった分子数・最大 1 分子の寄与・上位 5 分子の和)
出力: experiments/evidence/p038-g0/review.json
  CUDA_VISIBLE_DEVICES=2 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p038_review.py
"""
from __future__ import annotations

import ast
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.evalv2 import boot_ci  # noqa: E402

P = ROOT / "data/processed/p038"
OUT = ROOT / "experiments/evidence/p038-g0"
ORIG = ROOT / "data/external/dreams/DreaMS/dreams"
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")


def rr_of(arm):
    f = pd.read_parquet(P / f"feat_{arm}/features_molecule.parquet", columns=["qid", "is_truth", "fp_ll_mean_rk"])
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)


def orig_preproc():
    """原典の関数を抜き出して exec (重い import を避ける)。"""
    ns = {"np": np, "random": random}
    src = (ORIG / "utils/spectra.py").read_text()
    tree = ast.parse(src)
    su = types.SimpleNamespace()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"trim_peak_list", "pad_peak_list", "to_rel_intensity",
                                                               "prepend_precursor_peak", "normalize_mzs"}:
            g = dict(ns)
            exec(compile(ast.Module([node], []), "spectra.py", "exec"), g)
            setattr(su, node.name, g[node.name])
    dsrc = (ORIG / "utils/data.py").read_text()
    cls = next(n for n in ast.parse(dsrc).body if isinstance(n, ast.ClassDef) and n.name == "SpectrumPreprocessor")
    g = dict(ns, su=su, DataFormat=object)
    exec(compile(ast.Module([cls], []), "data.py", "exec"), g)
    return g["SpectrumPreprocessor"]


def main():
    import torch

    from casmi import dreams as dm
    from casmi.channels.pubfp import N_BITS_PUB, load_pair, pair_logits
    from p008_fpnet import Data

    res = {}
    # 1. ライブラリ別の学習行数
    D = Data(-1, 0.02, 7)
    row2idx = np.load(P / "row2idx.npy")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "ingest_lib"]).set_index("row")["ingest_lib"]
    lib_tr = meta.reindex(D.row[D.tr])
    okd = row2idx[D.row[D.tr]] >= 0
    res["train_rows_by_lib"] = {k: {"F": int(v), "D": int(okd[lib_tr.to_numpy() == k].sum())} for k, v in lib_tr.value_counts().items()}

    # 2. F_s7 の val top-1 (D と同じ val・decoy)
    vrng = np.random.default_rng(8)
    va = D.va[row2idx[D.row[D.va]] >= 0]
    vids = vrng.choice(va, size=2048, replace=False)
    dev = "cuda"
    nets = load_pair(str(ROOT / "data/processed/p008/fpnet/fp_single_all_s7.pt"), str(ROOT / "data/processed/p008/fpnet/fp_merged_all_s7.pt"), dev)
    cols = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev", "ionization_mode"]
    tr = pq.read_table(ROOT / "data/raw/train.parquet", columns=cols).take(D.row[vids]).to_pandas()
    Lf, _ = pair_logits([tr.iloc[[i]] for i in range(len(tr))], nets, dev)  # 1 spectrum = 1 分子 (F_s7 の単独 spectrum の logits)
    PFP = np.unpackbits(D.pfp_packed, axis=1)[:, :N_BITS_PUB].astype(np.float32)
    acc = []
    for j, s in enumerate(range(0, 2048, 128)):
        ids = vids[s:s + 128]
        cand = np.concatenate([D.pos[ids, None], D.negs(D.pos[ids], 63, np.random.default_rng(s))], 1)
        z = Lf[s:s + 128]
        raw = np.einsum("bkn,bn->bk", PFP[cand], z)
        acc.append(float((raw.argmax(1) == 0).mean()))
    res["val_hardneg_top1_same_vids"] = {"F_s7_pair": float(np.mean(acc)),
                                         "D1_e2": json.load(open(P / "head/d1_s0_e2.json"))["final_val_hardneg_top1"],
                                         "D0_s0": json.load(open(P / "head/d0_s0.json"))["final_val_hardneg_top1"],
                                         "note": "val = Data(-1, 0.02, seed 7) の正イオン ≤ 1000 から rng(8) で 2,048 本、decoy は rng(s) の一様 63 (p038_head と同じ)"}
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    jmask = qs["qid"].isin(q.index[q["set"].str.startswith("J-")]).to_numpy() & (row2idx[qs["row"].to_numpy()] >= 0)
    Fj = np.load(ROOT / "data/processed/p020/f100/logits_all_s7.npy", mmap_mode="r")
    Dj = np.load(P / "logits_d1_s0_e2.npy", mmap_mode="r")
    ix = np.nonzero(jmask)[0][::7]
    res["logit_sd_J_rows"] = {"F_s7": float(np.asarray(Fj[ix], np.float32).std()), "D1_e2": float(np.asarray(Dj[ix], np.float32).std()), "n_rows": int(len(ix))}

    # 3. 前処理の parity (原典の SpectrumPreprocessor)
    SP = orig_preproc()
    fmt = types.SimpleNamespace(max_peaks_n=128, max_prec_mz=1000.0)
    sp = SP(fmt, prec_intens=1.1, n_highest_peaks=100)
    t = pq.read_table(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]).take(D.row[vids]).to_pandas()
    # 自前は argsort(kind="stable")、原典は既定 (quicksort) → 上位 100 本の境で同じ強度の peak が並ぶとき、残す peak が入れ替わる。
    # 強度の並び (多重集合) は一致し、違いは同点の peak の選び方だけであることを確かめ、件数を記録する
    n_exact, n_tie_only = 0, 0
    for m, i, p in zip(t["ms2_mzs"], t["ms2_normalized_intensities"], t["precursor_mz"]):
        a = sp(np.stack([np.asarray(m), np.asarray(i)]), prec_mz=p, high_form=False)
        b = dm.preprocess(m, i, p)
        assert a.shape == b.shape, (a.shape, b.shape)
        if np.abs(a - b).max() < 1e-4:
            n_exact += 1
            continue
        assert np.abs(np.sort(a[:, 1]) - np.sort(b[:, 1])).max() < 1e-6 and abs(a[0, 0] - b[0, 0]) < 1e-6, "同点以外の違い"
        ii, mm = np.asarray(i), np.asarray(m, np.float32)
        cut = np.sort(ii)[::-1][99]
        sw = np.setxor1d(a[1:, 0][a[1:, 0] > 0], b[1:, 0][b[1:, 0] > 0])  # 片方にだけ残った m/z
        raw_it = ii[np.isin(mm, sw)]
        assert len(raw_it) and np.allclose(raw_it, cut), "境の同点以外の peak が入れ替わっている"
        n_tie_only += 1
    res["preprocess_parity"] = {"n": int(len(t)), "exact": n_exact, "tie_break_only": n_tie_only,
                                "note": "違いは上位 100 本の境で同じ強度の peak のどれを残すかだけ (自前 stable / 原典 quicksort)。学習と推論で同じ自前の規則を使う"}

    # 4-6. panel の層
    arms = {k: rr_of(k) for k in ["F", "Fs7", "Fs7D_d1s0_e2", "Fs7D_d1s0", "Dalone_d1s0_e2", "Dalone_d1s0"]}
    has_d = qs.assign(h=row2idx[qs["row"].to_numpy()] >= 0).groupby("qid")["h"].any()
    for k in ["Dalone_d1s0_e2", "Dalone_d1s0"]:
        arms[k] = arms[k].where(has_d.reindex(arms[k].index).fillna(False).to_numpy(), 0.0)
    rng = np.random.default_rng(0)
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"]).drop_duplicates("group_id").set_index("group_id")["np_score"]
    edges = json.load(open(ROOT / "data/processed/strata/strata_v1_edges.json"))["J-alt"]["np_score"]
    res["epochs"], res["np_tertile"] = {}, {}
    for s in ["J-alt", "J-np", "J-e180"]:
        ids = q.index[q["set"] == s]
        v = {k: x.reindex(ids).fillna(0.0) for k, x in arms.items()}
        hd = has_d.reindex(ids).fillna(False).to_numpy()
        res["epochs"][s] = {
            "fuse_1ep": round(float((v["Fs7D_d1s0"] - v["F"]).mean()), 4), "fuse_2ep": round(float((v["Fs7D_d1s0_e2"] - v["F"]).mean()), 4),
            "dalone_minus_fs7_hasd_1ep": round(float((v["Dalone_d1s0"] - v["Fs7"])[hd].mean()), 4),
            "dalone_minus_fs7_hasd_2ep": round(float((v["Dalone_d1s0_e2"] - v["Fs7"])[hd].mean()), 4)}
        npz = g.reindex(q.loc[ids, "group_id"]).to_numpy()
        lay = pd.cut(npz, [-np.inf, edges[0], edges[1], np.inf], labels=["low", "mid", "high"])
        out = {}
        for L in ["low", "mid", "high"]:
            m = np.asarray(lay == L)
            dF = (v["Fs7D_d1s0_e2"] - v["F"]).to_numpy()[m]
            dD = (v["Dalone_d1s0_e2"] - v["Fs7"]).to_numpy()[m & hd]
            out[L] = {"n": int(m.sum()), "fuse_d": round(float(dF.mean()), 4), "fuse_ci95": [round(c, 4) for c in boot_ci(dF, rng)],
                      "dalone_d_hasd": round(float(dD.mean()), 4) if len(dD) else None}
        res["np_tertile"][s] = out
    ids = q.index[q["set"] == "J-np"]
    d = (arms["Fs7D_d1s0_e2"] - arms["F"]).reindex(ids).fillna(0.0).to_numpy()
    srt = np.sort(d)[::-1]
    res["jnp_spread"] = {"n_up": int((d > 0).sum()), "n_down": int((d < 0).sum()), "median": float(np.median(d)),
                         "max_one_share": round(float(srt[0] / d.sum()), 3), "top5_sum_over_n": round(float(srt[:5].sum() / len(d)), 4),
                         "mean": round(float(d.mean()), 4)}
    json.dump(res, open(OUT / "review.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
