"""PROP-136 段 1: Ahmed の学習コード (scripts/p136/ahmed/) が読む work/ を、自前の入力 (train・pool_v1) で 2 通り作る。

  work_s = 提出用の版 R_s: Ahmed の fold (np, nplib, syn, plusk, twin) を外す。候補 DB = pool_v1 の全部
  work_m = 測る版 R_m: up1 と同じ行 (roles_v2 の spectra.excl != '' の行を外す) と pool_v1 − excl_keys。
           検証の組 = 練習問題 (role sim) の構造ごと外した側の行 (EV1・FC1 と交わらないことを assert)

project の .venv で回す (casmi.roles の封印の器を使う。Ahmed の包みも package 名が casmi なので、学習は .venv_p136 で別に回す)。
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/prep_work.py
出力: data/processed/p136/{spec_cache,work_s,work_m}/ と work_*/prep.json (行の数・sha256)。学習の側は P136_EXPECT_NTR で数を照らす
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "src"))
from casmi import roles  # noqa: E402

DATA = Path(os.path.realpath(WT / "data"))
P = DATA / "processed" / "p136"
V2 = DATA / "external/pub420/ds/casmi26-v2-pool"
POOL = DATA / "processed/candidate_db/pool_v1/pool.parquet"
FP = DATA / "processed/p096/fp_ahmed/pool_v1_fp10226.npy"
FPOK = DATA / "processed/p096/fp_ahmed/pool_v1_fp10226_ok.npy"
TRIAL = P / "trial/repo/work"
SPEC = P / "spec_cache"
HOLD_S = ("np", "nplib", "syn", "plusk", "twin")


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def link(src: Path, dst: Path):
    src = Path(os.path.realpath(src))
    assert src.exists(), src
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def spec_cache():
    SPEC.mkdir(parents=True, exist_ok=True)
    for f in ("spec_mz.npy", "spec_it.npy", "spec_off.npy", "spec_meta.parquet", "split.parquet"):
        if not (SPEC / f).exists():
            shutil.move(str(TRIAL / f), str(SPEC / f))   # 検査 2 で Ahmed の 03・04 が作った物 (log の件数と一致済み)
    m = pd.read_parquet(SPEC / "spec_meta.parquet", columns=["sid", "precursor_mz", "lib"])
    t = pd.read_parquet(DATA / "raw/train.parquet", columns=["precursor_mz"])
    assert len(m) == len(t) == 2539608 and np.allclose(m.precursor_mz.to_numpy(), t.precursor_mz.to_numpy()), "spec の行 != train の行"
    return m


def write_pool(wdir: Path, drop_keys: set) -> pd.DataFrame:
    pool = pd.read_parquet(POOL, columns=["pidx", "key", "formula", "mass"])
    fp = np.load(FP, mmap_mode="r"); ok = np.load(FPOK)
    assert fp.shape == (len(pool), 1279) and ok.all(), (fp.shape, ok.mean())
    assert (pool.pidx.to_numpy() == np.arange(len(pool))).all() and pool.key.is_unique
    keep = ~pool.key.isin(drop_keys).to_numpy()
    sub = pool[keep].reset_index(drop=True)
    o = np.argsort(sub.mass.to_numpy(), kind="stable")   # Data.negatives は質量の昇順を前提に searchsorted する
    sub = sub.iloc[o].reset_index(drop=True)
    rows = np.nonzero(keep)[0][o]
    sub[["key", "mass", "formula"]].assign(pool_v1_row=rows).to_parquet(wdir / "pool_meta.parquet", index=False)
    np.save(wdir / "pool_fp.npy", np.ascontiguousarray(fp[rows]))
    return sub


def build(name: str, meta: pd.DataFrame):
    wdir = P / f"work_{name}"
    wdir.mkdir(parents=True, exist_ok=True)
    for f in ("spec_mz.npy", "spec_it.npy", "spec_off.npy", "spec_meta.parquet"):
        link(SPEC / f, wdir / f)
    link(V2 / "train_structs.parquet", wdir / "train_structs.parquet")
    link(V2 / "fp_bits.npy", wdir / "fp_bits.npy")
    xk = roles.excl_keys() if name == "m" else set()
    pool = write_pool(wdir, xk)
    st = pd.read_parquet(wdir / "train_structs.parquet", columns=["sid", "key"])
    assert (st.sid.to_numpy() == np.arange(len(st))).all()
    k2p = dict(zip(pool.key, range(len(pool))))
    sid2pid = np.array([k2p.get(k, -1) for k in st.key], dtype=np.int64)
    sid = meta.sid.to_numpy(np.int64)
    info = dict(name=name, pool_n=len(pool), pool_dropped=int(712916 - len(pool)),
                structs_not_in_pool=int((sid2pid < 0).sum()))
    if name == "s":
        link(SPEC / "split.parquet", wdir / "split.parquet")
        sp = pd.read_parquet(wdir / "split.parquet")
        fold = np.array(["train"] * len(st), dtype=object); fold[sp.sid.to_numpy()] = sp.fold.to_numpy()
        tr = np.nonzero(~np.isin(fold[sid], HOLD_S) & (sid2pid[sid] >= 0))[0]
        tr_full = np.nonzero(sid2pid[sid] >= 0)[0]
        info.update(n_train_hold=int(len(tr)), n_train_full=int(len(tr_full)), folds=sp.fold.value_counts().to_dict())
    else:
        pd.DataFrame({"sid": np.zeros(0, np.int64), "fold": np.zeros(0, object)}).to_parquet(wdir / "split.parquet", index=False)
        er = roles.excl_rows()
        rx = np.zeros(len(meta), bool); rx[er.row.to_numpy(np.int64)] = True
        np.save(wdir / "row_excl.npy", rx)
        tr = np.nonzero(~rx & (sid2pid[sid] >= 0))[0]
        # 封印の器: 学習の行 (正例) と pool (decoy・正例の FP) の key
        roles.assert_upstream_sealed(rows=tr, keys=set(pool.key), where="p136 work_m (Ahmed 06_train_fpnet)")
        # 検証の組: role sim ∧ holdout struct の構造の行 (学習の外)。EV1 (dev)・FC1 (final) と key・塊で交わらない
        s2 = roles._structs()
        vk = set(s2.key[(s2.role == "sim") & (s2.holdout == "struct")])
        seal = set(s2.key[s2.role.isin(["dev", "final"])])
        assert not (vk & seal)
        scl = set(s2.cluster[s2.key.isin(seal)])
        vk_all = len(vk)
        vk = set(s2.key[s2.key.isin(vk) & ~s2.cluster.isin(scl)])   # EV1・FC1 と塊を共有する構造は検証にも入れない
        vcl = set(s2.cluster[s2.key.isin(vk)])
        assert not (vcl & scl) and vk_all - len(vk) < 50, (len(vcl & scl), vk_all - len(vk))
        skey = st.key.to_numpy()[sid]
        cand = np.nonzero(np.isin(skey, list(vk)) & rx)[0]
        assert len(cand) > 5000, len(cand)
        rng = np.random.default_rng(123)
        pick = rng.permutation(cand)
        np_ids, nplib_ids, syn_ids = np.sort(pick[:1184]), np.sort(pick[1184:3184]), np.sort(pick[3184:4684])
        assert not np.isin(np.concatenate([np_ids, nplib_ids, syn_ids]), tr).any()
        np.savez(wdir / "val.npz", np_ids=np_ids, nplib_ids=nplib_ids, syn_ids=syn_ids)
        info.update(n_train=int(len(tr)), n_row_excl=int(rx.sum()), val_cand=int(len(cand)),
                    val_struct=len(vk), val_struct_drop_cluster=vk_all - len(vk), roles=roles.ROLES_VERSION, row_excl_sha=sha(wdir / "row_excl.npy"),
                    val_sha=sha(wdir / "val.npz"))
    info["sha256"] = {f: sha(wdir / f) for f in ("pool_meta.parquet", "pool_fp.npy", "split.parquet", "fp_bits.npy",
                                                 "train_structs.parquet", "spec_meta.parquet")}
    json.dump(info, open(wdir / "prep.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in info.items() if k != "sha256"}, ensure_ascii=False, default=str), flush=True)


def main():
    meta = spec_cache()
    for name in ("s", "m"):
        build(name, meta)


if __name__ == "__main__":
    main()
