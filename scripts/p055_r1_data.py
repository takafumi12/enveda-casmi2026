#!/usr/bin/env python3
"""PROP-055 R1 の組 (R): PubChem の list と R1 の表を、露出分子だけ A-pos の z で作り直す (学習表 = train fold 0-3、J = 3 抽出)。

A-pos の z を入れる所 (049 の規約パッチ CONS_CELL と同じ形): PubChem の 2 段 (K1 段の s1 = A の FPNet、上位 100 段の s2) と
  sim5・sim1 の FPNet 上位 5 件。窓の中心 (全 spectrum の中性質量) と MetFrag は全 spectrum。
  学習表: s1 = A の FPNet の OOF の half (残した行)、s2・sim = A' の OOF の half を残した行の merged で作り直した行 (p055_trainlogits)
  J     : s1 = A の FPNet の 2 half 平均 (残した行)、s2・sim = F100 の A-pos の行 (data/processed/p049/logits/<抽出>/apos.npy)
段 (順に実行、出力はすべて data/processed/p055/ の下。共有の表は読むだけ):
  pc      : 露出分子の PubChem の list を p010_pubchem_cands.work で作る (A-pos と基準の規則の両方)。基準の規則の list は
            既存 (学習 = p010/pc/t0_k1x2000_fix の k1 2000、J = p020/pc/<抽出>) と比べる (R0 (f))。A-pos の list で露出分子の行を
            置き換えた表を p055/pc/{train,t0,t101,t102}_{base,apos}.parquet (+ .mol.parquet) に
  pool    : J 用 = p020/pool_m1c + 新しい key → p055/pool/、学習表用 = p010/pool_m1b + 新しい key → p055/pool_train/
            (先頭は元の pool と一致を assert)。元の学習表は pool_m1b、J の表は pool_m1c で作られていて、同じ key でも代表の
            SMILES (荷電の表記) が違う行があり、類縁 (sim5・sim1) の ECFP が変わる (R0 (g) の 1 回目で 4 分子 8 行、p055-r0g-run1)
  mfprep  : MetFrag を (qid, key) で引き継ぎ、無い組だけ p055/mf_work/<set>/cand.parquet に (p002_metfrag.py で計算)
  mfmerge : 引き継ぎ + 計算 → p055/mf/<set>.parquet (p055 の pool の pidx)
  tables  : p017_data.build を wrapper で 8 表 (train / jt0 / jt101 / jt102 × base / apos) → p055/r1data/{base,apos}/。
            base の表は既存 (p017/data/train_pc・p020/r1data/jt*_pc) と行単位で一致を assert (R0 (g))
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1_data.py <段>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CASMI_P002_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "data/processed/p008/own"))

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import p010_pubchem_cands as PC  # noqa: E402
from casmi.oof import oof_half  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import IDX_DIR, PubChemIndex  # noqa: E402

P = ROOT / "data/processed"
W = P / "p055"
EV = ROOT / "experiments/evidence/p055-r0"
EXS = ["t0", "t101", "t102"]
QDIR = {"train": P / "p008/own", "t0": P / "p020/f100r1/t0", "t101": P / "p020/f100r1/t101", "t102": P / "p020/f100r1/t102"}
ADIR = {"train": P / "p008/own", "t0": P / "p008/own", "t101": P / "p008/own_rs101", "t102": P / "p008/own_rs102"}
F100 = {"t0": P / "p020/f100", "t101": P / "p020/f100_rs101", "t102": P / "p020/f100_rs102"}
SETS_OF = {"t0": ["J-alt", "J-np", "J-c1"], "t101": ["J-alt"], "t102": ["J-alt"]}
OLD_PC = {"train": P / "p010/pc/t0_k1x2000_fix.parquet", "t0": P / "p020/pc/t0.parquet", "t101": P / "p020/pc/t101.parquet",
          "t102": P / "p020/pc/t102.parquet"}
QS_MF = {"train": P / "p002/query_spectra.parquet", "t0": P / "p002/query_spectra.parquet",
         "t101": P / "p005_rs101/query_spectra.parquet", "t102": P / "p005_rs102/query_spectra.parquet"}
N_TRAIN_CHECK = 150      # 学習表の基準の規則の照合に使う露出分子の数 (先頭から)
PCOLS = ["qid", "k1", "prow", "smiles", "key", "charge", "mass", "s1", "r1", "s2", "r2", "is_truth"]


def keep_sets():
    """set ごとに {qid: (qs_pos 全行, keep の bool)}。露出分子だけ。"""
    out = {}
    kp = pd.read_parquet(W / "trainlogits/keep.parquet")
    trq = set(pd.read_parquet(P / "p017/data/train_pc.parquet", columns=["qid"])["qid"])
    g = kp[kp["exposed"] & kp["qid"].isin(trq)]
    out["train"] = {k: (d["qs_pos"].to_numpy(), d["keep"].to_numpy()) for k, d in g.groupby("qid", sort=True)}
    for e in EXS:
        s = pd.read_parquet(P / f"p049/sel_{e}.parquet").sort_values("qs_pos")
        s = s[s["set"].isin(SETS_OF[e])]
        ex = s.groupby("qid")["keep_apos"].transform(lambda x: (~x).any())
        out[e] = {k: (d["qs_pos"].to_numpy(), d["keep_apos"].to_numpy()) for k, d in s[ex].groupby("qid", sort=True)}
    return out


def tasks_for(name, mols, rule):
    """p010_pubchem_cands.work の task (qid, masses, LA, LP, truth)。rule = base (全行・既存の logits) / apos (残した行)。"""
    q = pd.read_parquet(QDIR[name] / "queries.parquet").set_index("qid")
    qs = pd.read_parquet(QDIR[name] / "query_spectra.parquet").reset_index(drop=True)
    meta = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    m_of = pd.Series(neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"]), index=meta["row"])
    lrows = np.load(ADIR[name] / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    LA = [np.load(ADIR[name] / f"fpnet_h{h}_logits.npy", mmap_mode="r") for h in (0, 1)]
    if name == "train":
        LP = np.load(W / ("trainlogits/oof_base.npy" if rule == "base" else "trainlogits/oof_apos.npy"), mmap_mode="r")
    else:
        LP = np.load(F100[name] / "logits_all_avg.npy", mmap_mode="r") if rule == "base" else \
            np.load(P / f"p049/logits/{name}/apos.npy", mmap_mode="r")
    out = []
    for qid in mols:
        pos, kp = mols[qid]
        assert (qs["qid"].to_numpy()[pos] == qid).all(), f"{name} {qid}: qs_pos の対応が違う"
        rows = qs["row"].to_numpy()[pos]
        k = np.ones(len(pos), bool) if rule == "base" else kp
        pa = lpos.reindex(rows).to_numpy()
        assert not np.isnan(pa).any(), f"{qid}: A の FPNet logits が無い"
        pa = pa.astype(np.int64)
        if name == "train":
            h = int(oof_half(q.loc[qid, "group_id"], 0))
            la = LA[1 - h][pa][k].astype(np.float32)
        else:
            la = ((LA[0][pa].astype(np.float32) + LA[1][pa].astype(np.float32)) / 2)[k]
        lp = LP[pos][k].astype(np.float32)
        assert np.isfinite(lp).all() and np.isfinite(la).all(), f"{name} {qid}: logits に非有限"
        out.append((qid, m_of.reindex(rows).to_numpy(), la, lp, q.loc[qid, "truth_smiles"]))
    return out, q


def run_pc(tasks, q, name, workers):
    PC.P002 = QDIR[name]
    PC.G.update(ix=PubChemIndex(os.environ.get("P006_IDX", IDX_DIR)), k1s=[2000], k=100,
                bits_pub=np.load(P / "p008/public/coco/fp_bits.npy"), akeys=PC.a_prime_keys(q.loc[[t[0] for t in tasks]]))
    dfs, recs = [], []
    with get_context("fork").Pool(workers) as pool:
        for df, t in pool.imap_unordered(PC.work, tasks, chunksize=1):
            dfs.append(df)
            recs.append(t)
    return pd.concat(dfs, ignore_index=True), pd.DataFrame(recs)


def same_pc(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    a = a.sort_values(["qid", "r2"]).reset_index(drop=True)[PCOLS]
    b = b.sort_values(["qid", "r2"]).reset_index(drop=True)[PCOLS]
    if len(a) != len(b):
        return {"same_len": False, "len": [len(a), len(b)]}
    r = {"same_len": True, "n": len(a)}
    for c in PCOLS:
        if c in ("s1", "s2", "mass"):
            r[c] = float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) if len(a) else 0.0
        elif c in ("k1", "prow", "charge", "r1", "r2"):   # 型 (int / float) が表で違うので値で比べる
            r[c] = int((a[c].to_numpy(float) != b[c].to_numpy(float)).sum())
        else:
            r[c] = int((a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()).sum())
    return r


def step_pc(workers):
    t0 = time.time()
    (W / "pc").mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    ks = keep_sets()
    rep = {"n_exposed": {k: len(v) for k, v in ks.items()}}
    print(json.dumps(rep), flush=True)
    for name in ["train"] + EXS:
        old = pd.read_parquet(OLD_PC[name])
        if "k1" in old:
            old = old[old["k1"] == 2000]
        oldm = pd.read_parquet(str(OLD_PC[name]).replace(".parquet", ".mol.parquet"))
        mols = ks[name]
        chk = dict(list(mols.items())[:N_TRAIN_CHECK]) if name == "train" else mols
        tb, q = tasks_for(name, chk, "base")
        pb, mb = run_pc(tb, q, name, workers)
        cmp = same_pc(pb, old[old["qid"].isin(set(pb["qid"]))])
        cmp["window_n_diff"] = int((mb.set_index("qid")["window_n"] != oldm.set_index("qid")["window_n"].reindex(mb["qid"])).sum())
        rep[f"R0f_{name}"] = cmp
        print(name, "R0 (f)", json.dumps(cmp), f"{time.time() - t0:.0f}s", flush=True)
        ok = cmp.get("same_len") and all(cmp[c] == 0 for c in PCOLS if c not in ("s1", "s2", "mass")) \
            and max(cmp["s1"], cmp["s2"], cmp["mass"]) <= 1e-6 and cmp["window_n_diff"] == 0
        if not ok:
            json.dump(rep, open(EV / "r1_pc.json", "w"), ensure_ascii=False, indent=1, default=int)
        assert ok, f"R0 (f) 不通過: {name} {cmp}"
        ta, q = tasks_for(name, mols, "apos")
        pa, ma = run_pc(ta, q, name, workers)
        assert set(pa["qid"]) <= set(mols) and len(set(pa["qid"])) > 0.9 * len(mols)
        exq = set(mols)
        new = pd.concat([old[~old["qid"].isin(exq)], pa[old.columns.intersection(pa.columns)]], ignore_index=True)
        newm = pd.concat([oldm[~oldm["qid"].isin(exq)], ma[oldm.columns.intersection(ma.columns)]], ignore_index=True)
        assert len(newm) == len(oldm), f"{name}: mol 表の分子数が変わった"
        old.to_parquet(W / "pc" / f"{name}_base.parquet", index=False)
        oldm.to_parquet(W / "pc" / f"{name}_base.mol.parquet", index=False)
        new.to_parquet(W / "pc" / f"{name}_apos.parquet", index=False)
        newm.to_parquet(W / "pc" / f"{name}_apos.mol.parquet", index=False)
        o2 = old[old["qid"].isin(exq)]
        rep[f"apos_{name}"] = {"n_mol": len(exq), "rows_old": len(o2), "rows_new": len(pa),
                               "truth_in_top50_old": int(o2[(o2["r2"] <= 50) & o2["is_truth"]]["qid"].nunique()),
                               "truth_in_top50_new": int(pa[(pa["r2"] <= 50) & pa["is_truth"]]["qid"].nunique()),
                               "key_overlap_frac": float(len(set(zip(pa["qid"], pa["key"])) & set(zip(o2["qid"], o2["key"])))
                                                         / max(len(pa), 1))}
        print(name, "apos", json.dumps(rep[f"apos_{name}"]), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(rep, open(EV / "r1_pc.json", "w"), ensure_ascii=False, indent=1, default=int)
    print("DONE pc", flush=True)


POOL_SRC = {"pool": P / "p020/pool_m1c", "pool_train": P / "p010/pool_m1b"}


def pool_of(name):
    return W / ("pool_train" if name == "train" else "pool")


def step_pool():
    for dst, src in POOL_SRC.items():
        names = ["train"] if dst == "pool_train" else EXS
        if not (W / dst / "fp6930.npy").exists():
            build_pool(src, W / dst, names)


def build_pool(src, out, names):
    from casmi.channels.pubfp import fingerprints_pub
    from casmi.fp import fingerprints

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(src / "pool.parquet")
    assert (pool["pidx"].to_numpy() == np.arange(len(pool))).all() and not pool["key"].duplicated().any()
    pc = pd.concat([pd.read_parquet(W / "pc" / f"{n}_apos.parquet", columns=["key", "smiles", "charge", "mass"])
                    for n in names], ignore_index=True)
    new = pc[~pc["key"].isin(set(pool["key"]))].assign(c0=lambda d: d["charge"] != 0)
    new = new.sort_values(["key", "c0"], kind="stable").drop_duplicates("key").sort_values("key")
    add = pd.DataFrame({"pidx": np.arange(len(pool), len(pool) + len(new)), "key": new["key"].to_numpy(),
                        "smiles": new["smiles"].to_numpy(), "mass": new["mass"].to_numpy(), "j_group": -1})
    fp, fp6 = np.load(src / "fp.npy"), np.load(src / "fp6930.npy")
    print(out.name, f"元 {src.name}", flush=True)
    assert len(fp) == len(fp6) == len(pool)
    bits = np.load(P / "p008/public/coco/fp_bits.npy")
    if len(add):
        fa, f6a = fingerprints(add["smiles"].tolist()), fingerprints_pub(add["smiles"].tolist(), bits)
        assert (np.unpackbits(f6a, axis=1).sum(1) > 0).mean() > 0.99, "6,930 bit FP がほぼ全ゼロ"
        fp, fp6 = np.concatenate([fp, fa]), np.concatenate([fp6, f6a])
    pd.concat([pool, add[pool.columns]], ignore_index=True).to_parquet(out / "pool.parquet", index=False)
    np.save(out / "fp.npy", fp)
    np.save(out / "fp6930.npy", fp6)
    json.dump({"src": str(src), "n_src": len(pool), "n_add": len(add), "seconds": round(time.time() - t0)}, open(out / "meta.json", "w"))
    print(f"{src.name} {len(pool):,} + 新しい key {len(add):,}", flush=True)


def mf_tables(name):
    """p055 の pool の pidx で、base / apos の表の (qid, key) の MetFrag (引き継げる分) と、計算が要る組。"""
    pool = pd.read_parquet(pool_of(name) / "pool.parquet", columns=["pidx", "key"])
    kc = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    pc = pd.concat([pd.read_parquet(W / "pc" / f"{name}_{r}.parquet", columns=["qid", "key"]) for r in ("base", "apos")])
    pc = pc.drop_duplicates().reset_index(drop=True)
    pc["pidx"] = kc.reindex(pc["key"]).to_numpy()
    assert pc["pidx"].notna().all(), f"{name}: PubChem の候補が p055 の pool に無い"
    pc["pidx"] = pc["pidx"].astype("int64")
    if name == "train":
        pk = pd.read_parquet(P / "p010/pool_m1b/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
        old = pd.read_parquet(P / "p010/m1b/t0/metfrag.parquet")
    else:
        pk = pd.read_parquet(P / "p020/pool_m1c/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
        old = pd.read_parquet(P / f"p020/mf/{name}.parquet")
    old["key"] = pk.reindex(old["pidx"]).to_numpy()
    old = old.drop(columns=["pidx"]).drop_duplicates(["qid", "key"])
    return pc.merge(old, on=["qid", "key"], how="left")


def step_mf(stage):
    for name in ["train"] + EXS:
        m = mf_tables(name)
        # 基準の表の組で元から MetFrag が無いもの (p017 では 0 で埋めた < 1%) は計算しない (基準の表の一致を保つ)
        bk = set(map(tuple, pd.read_parquet(W / "pc" / f"{name}_base.parquet", columns=["qid", "key"]).to_numpy()))
        inb = np.array([(u, k) in bk for u, k in zip(m["qid"], m["key"])])
        need = m[m["mf_mean"].isna() & m["mf_max"].isna() & ~inb][["qid", "pidx"]]
        w = W / "mf_work" / name
        if stage == "prepare":
            w.mkdir(parents=True, exist_ok=True)
            if not (w / "metfrag.parquet").exists():
                need.to_parquet(w / "cand.parquet", index=False)
                (w / "pool_used.txt").write_text("pool_train" if name == "train" else "pool")
            qs = w / "query_spectra.parquet"
            if not qs.exists():
                os.symlink(QS_MF[name], qs)
            print(name, f"MetFrag 行 {len(m):,} / 引き継ぎ {len(m) - len(need):,} / 計算 {len(need):,}", flush=True)
        else:
            new = pd.read_parquet(w / "metfrag.parquet") if len(need) else \
                pd.DataFrame(columns=["qid", "pidx", "mf_mean", "mf_max", "mf_npeak_max"])
            if name == "train" and len(new) and (w / "pool_used.txt").read_text().strip() != "pool_train":
                # 1 回目の計算は p055/pool (pool_m1c 基) の pidx で行った → key で pool_train の pidx に付け替える
                k0 = pd.read_parquet(W / "pool/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
                k1 = pd.read_parquet(W / "pool_train/pool.parquet", columns=["pidx", "key"]).set_index("key")["pidx"]
                new["pidx"] = k1.reindex(k0.reindex(new["pidx"]).to_numpy()).to_numpy()
                assert new["pidx"].notna().all(), "MetFrag の key が pool_train に無い"
                new["pidx"] = new["pidx"].astype("int64")
            assert set(map(tuple, new[["qid", "pidx"]].to_numpy())) == set(map(tuple, need.to_numpy())), f"{name}: 計算した組が違う"
            assert len(new) == len(need), f"{name}: 計算した MetFrag の行数が違う"
            got = m.dropna(subset=["mf_mean", "mf_max"], how="all")[["qid", "pidx", "mf_mean", "mf_max", "mf_npeak_max"]]
            mf = pd.concat([got, new], ignore_index=True)
            assert len(mf) == len(m) - int((m["mf_mean"].isna() & m["mf_max"].isna() & inb).sum())
            assert not mf.duplicated(["qid", "pidx"]).any()
            (W / "mf").mkdir(parents=True, exist_ok=True)
            mf.to_parquet(W / "mf" / f"{name}.parquet", index=False)
            print(name, f"MetFrag {len(mf):,} 行 (計算 {len(new):,})", flush=True)


def apos_qdir(name):
    """A-pos の qdir: queries・cand は元の symlink、query_spectra は残した行だけ、logits_h0 = h1 = 残した行の A-pos の logits。"""
    d = W / "qdir" / name
    d.mkdir(parents=True, exist_ok=True)
    src = QDIR[name]
    for f in ("queries.parquet", "cand.parquet"):
        if not (d / f).exists():
            os.symlink(os.path.realpath(src / f), d / f)
    qs = pd.read_parquet(src / "query_spectra.parquet").reset_index(drop=True)
    qs["qs_pos"] = np.arange(len(qs))
    q = pd.read_parquet(src / "queries.parquet").set_index("qid")
    if name == "train":
        kp = pd.read_parquet(W / "trainlogits/keep.parquet")
        keep = pd.Series(True, index=qs.index)
        keep[kp["qs_pos"].to_numpy()] = kp["keep"].to_numpy()
        use = (qs["qid"].map(q["set"]) == "train").to_numpy() & keep.to_numpy()
        L = np.load(W / "trainlogits/oof_apos.npy", mmap_mode="r")
    else:
        s = pd.read_parquet(P / f"p049/sel_{name}.parquet").set_index("qs_pos")
        use = qs["qs_pos"].map(s["keep_apos"]).fillna(True).astype(bool).to_numpy() & qs["qid"].map(q["set"]).str.startswith("J-").to_numpy()
        L = np.load(P / f"p049/logits/{name}/apos.npy", mmap_mode="r")
    sub = qs[use]
    arr = np.ascontiguousarray(L[sub["qs_pos"].to_numpy()])
    assert np.isfinite(arr.astype(np.float32)).all(), f"{name}: 残した行の logits に非有限"
    sub.drop(columns=["qs_pos"]).reset_index(drop=True).to_parquet(d / "query_spectra.parquet", index=False)
    np.save(d / "logits_h0.npy", arr)
    if (d / "logits_h1.npy").exists():
        os.remove(d / "logits_h1.npy")
    os.symlink(d / "logits_h0.npy", d / "logits_h1.npy")
    return d


def step_tables(workers):
    import p017_data as PD

    rep = {}
    for rule in ("base", "apos"):
        PD.OUT = W / "r1data" / rule
        for name, dn in (("train", "train"), ("t0", "jt0"), ("t101", "jt101"), ("t102", "jt102")):
            PD.POOL = pool_of(name)
            cfg = dict(PD.SETS[dn])
            cfg["qdir"] = QDIR[name] if rule == "base" else apos_qdir(name)
            cfg["pc"] = W / "pc" / f"{name}_{rule}.parquet"
            cfg["mf"] = W / "mf" / f"{name}.parquet"
            if name != "train":
                cfg["base"] = P / "p020/base_f100_ap" / name
            PD.SETS[dn] = cfg
            PD.build(dn, workers)
            if rule == "base":
                ref = P / ("p017/data/train_pc.parquet" if name == "train" else f"p020/r1data/{dn}_pc.parquet")
                a = pd.read_parquet(PD.OUT / f"{dn}_pc.parquet")
                b = pd.read_parquet(ref)
                eq = {c: (bool(np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-9, equal_nan=True))
                          if a[c].dtype.kind == "f" else bool((a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all()))
                      for c in b.columns} if len(a) == len(b) else {"len": [len(a), len(b)]}
                rep[f"R0g_{dn}"] = eq
                print(dn, "R0 (g)", json.dumps(eq), flush=True)
                assert len(a) == len(b) and all(eq.values()), f"R0 (g) 不通過: {dn}"
    json.dump(rep, open(EV / "r1_tables.json", "w"), ensure_ascii=False, indent=1)
    print("DONE tables", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pc", "pool", "mfprep", "mfmerge", "tables"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    a = ap.parse_args()
    if a.step == "pc":
        step_pc(a.workers)
    elif a.step == "pool":
        step_pool()
    elif a.step == "mfprep":
        step_mf("prepare")
    elif a.step == "mfmerge":
        step_mf("merge")
    else:
        step_tables(a.workers)


if __name__ == "__main__":
    main()
