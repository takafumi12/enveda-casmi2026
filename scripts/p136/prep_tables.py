"""PROP-136 段 1: 表 4 種のうち学び直す 2 つ (fragnet の stageA/B、derivation の prior_tables) の作業の根を作る。

司令の決め (11-10 23:15、PROP §2.1 の表の下の注記):
  * 候補 DB の行ごとの record 表 3 種 (fragnet rec_*・frag2 pool_*・analog_struct pool_*) は PROP-103 の
    tables_v1/res を R_s・R_m とも再利用する (行の並びは tables_v1/pool/pool_meta.parquet)
  * R_s の split = Ahmed の 5 fold (np・nplib・syn・plusk・twin) を hold (spec_cache/split.parquet)
  * R_m の split = excl_keys を hold に足す (train に居ない excl_keys も hold の行に入れる)。
    学習の spectrum からは up1 の外す行 (row_excl) も外す (res_fragnet sets の P136_ROW_EXCL)

根の形 (Ahmed の相対 path: HERE = ROOT/work/analysis/fe_v4、ROOT/src/casmi、cwd = ROOT の work/...):
  data/processed/p136/tab_<name>/
    src/casmi                       <- scripts/p136/ahmed/casmi の写し
    work/{pool_meta,pool_fp,fp_bits,pool_frag_off,pool_frag_mass}  <- tables_v1/pool (link)
    work/{spec_*,train_structs.parquet}                              <- p136/spec_cache・casmi26-v2-pool (link)
    work/split.parquet              <- s: spec_cache の split (link) / m: 作る
    work/analysis/fe_v4/*.py, fams/ <- 写し。res/ は実体の dir、record 表は tables_v1/res から link
    work/analysis/engine_v6/code/casmi <- engine_v6_casmi の写し
    work/analysis/class3_v2/*.py    <- 写し (prior_tables.pkl はここに出る)
    work/analysis/v1fe/code/casmi   <- v1fe_code_casmi の写し (模擬の問いで使う)

  .venv/bin/python scripts/p136/prep_tables.py s|m
  .venv/bin/python scripts/p136/prep_tables.py check s|m    (build の後: 件数と封印の検査 → evidence に json)
"""
import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from casmi import roles  # noqa: E402

AH = Path(__file__).resolve().parent / "ahmed"
DATA = Path("/path/to/enveda/data")
P = (DATA / "processed" / "p136").resolve()
T1 = (DATA / "processed" / "p103" / "s2" / "tables_v1").resolve()
V2 = (DATA / "external" / "pub420" / "ds" / "casmi26-v2-pool").resolve()
SPEC = P / "spec_cache"
EV = REPO / "experiments" / "evidence" / "p136-s1"


def link(src: Path, dst: Path):
    src = Path(src).resolve()
    assert src.exists(), src
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def copytree(src: Path, dst: Path, pat=("*.py", "*.txt", "*.json", "*.sh")):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_dir():
            if f.name != "__pycache__":
                copytree(f, dst / f.name, pat)
        elif any(f.match(p) for p in pat):
            shutil.copy2(f, dst / f.name)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def build(name: str):
    R = P / f"tab_{name}"
    W = R / "work"
    A = W / "analysis"
    for d in (W, A / "fe_v4" / "res", A / "engine_v6", A / "class3_v2", A / "v1fe", R / "src"):
        d.mkdir(parents=True, exist_ok=True)
    copytree(AH / "casmi", R / "src" / "casmi")
    copytree(AH / "fe_v4", A / "fe_v4")
    copytree(AH / "engine_v6_casmi", A / "engine_v6" / "code" / "casmi")
    copytree(AH / "class3_v2", A / "class3_v2")
    copytree(AH / "v1fe_code_casmi", A / "v1fe" / "code" / "casmi")
    for f in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "pool_frag_off.npy", "pool_frag_mass.npy"):
        link(T1 / "pool" / f, W / f)
    for f in ("spec_mz.npy", "spec_it.npy", "spec_off.npy", "spec_meta.parquet"):
        link(SPEC / f, W / f)
    link(V2 / "train_structs.parquet", W / "train_structs.parquet")
    for fam in ("fragnet", "frag2", "analog_struct"):
        d = A / "fe_v4" / "res" / fam
        d.mkdir(parents=True, exist_ok=True)
        for f in (T1 / "res" / fam).iterdir():
            link(f, d / f.name)
    (A / "fe_v4" / "res" / "derivation").mkdir(parents=True, exist_ok=True)

    pm = pd.read_parquet(W / "pool_meta.parquet", columns=["key", "src"])
    st = pd.read_parquet(W / "train_structs.parquet", columns=["sid", "key"])
    assert len(pm) == 712916 and (st.sid.to_numpy() == np.arange(len(st))).all()
    info = dict(name=name, root=str(R), pool_n=len(pm), tables_v1_pool_meta_sha=sha(T1 / "pool" / "pool_meta.parquet"))
    if name == "s":
        link(SPEC / "split.parquet", W / "split.parquet")
        sp = pd.read_parquet(W / "split.parquet")
        info["folds"] = sp.fold.value_counts().to_dict()
    else:
        xk = roles.excl_keys()
        sp = pd.read_parquet(SPEC / "split.parquet")      # sid・inchikey14・key・fold (fold は Ahmed の物、R_m では使わない)
        assert (sp.sid.to_numpy() == np.arange(len(sp))).all() and (sp.key.to_numpy() == st.key.to_numpy()).all()
        fold = np.where(sp.key.isin(xk).to_numpy(), "excl", "train").astype(object)
        out = pd.DataFrame({"sid": sp.sid.to_numpy(), "inchikey14": sp.inchikey14.to_numpy(), "key": sp.key.to_numpy(), "fold": fold})
        extra = sorted(xk - set(sp.key))                   # train に居ない excl_keys (COCONUT 側の decoy・親から外す)
        out = pd.concat([out, pd.DataFrame({"sid": -1, "inchikey14": extra, "key": extra, "fold": "excl"})], ignore_index=True)
        out.to_parquet(W / "split.parquet", index=False)
        link(P / "work_m" / "row_excl.npy", W / "row_excl.npy")
        hold = set(out.key[out.fold != "train"])
        assert xk <= hold
        n_pool_x = int(pm.key.isin(xk).sum())
        info.update(excl_keys=len(xk), split_train=int((out.fold == "train").sum()), split_excl_train=int((fold == "excl").sum()),
                    split_excl_extra=len(extra), pool_in_excl=n_pool_x, row_excl=int(np.load(W / "row_excl.npy").sum()))
        assert n_pool_x == 712916 - 701511, n_pool_x      # prep_work の work_m の pool_dropped と同じ
    info["split_sha"] = sha(W / "split.parquet")
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"prep_tab_{name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))


def check(name: str):
    """build の後: sets.pkl・prior_rows.parquet の件数と封印 (R_m)"""
    R = P / f"tab_{name}"
    W = R / "work"
    res = W / "analysis" / "fe_v4" / "res"
    pm = pd.read_parquet(W / "pool_meta.parquet", columns=["key"])
    pkey = pm.key.to_numpy()
    sp = pd.read_parquet(W / "split.parquet")
    hold = set(sp.key[sp.fold != "train"])
    st = pd.read_parquet(W / "train_structs.parquet", columns=["key"]).key.to_numpy()
    meta_sid = pd.read_parquet(W / "spec_meta.parquet", columns=["sid"]).sid.to_numpy()
    out = dict(name=name)
    sets = pickle.load(open(res / "fragnet" / "sets.pkl", "rb"))
    spec = np.array([s["spec"] for s in sets], np.int64)
    pid = np.array([s["pid"] for s in sets], np.int64)
    dec = np.concatenate([s["dec"] for s in sets])
    keys = set(pkey[pid]) | set(pkey[dec]) | set(st[meta_sid[spec]])
    assert not (keys & hold), len(keys & hold)
    assert (st[meta_sid[spec]] == pkey[pid]).all()          # 正例の spectrum は正例の構造
    out["fragnet_sets"] = dict(n=len(sets), parts=pd.Series([s["part"] for s in sets]).value_counts().to_dict(),
                               dec_per_set=float(len(dec) / len(sets)), keys=len(keys))
    pr = W / "analysis" / "class3_v2" / "prior_rows.parquet"
    if pr.exists():
        d = pd.read_parquet(pr)
        par = set(pkey[d.pid.unique()])
        assert not (par & hold), len(par & hold)
        out["derivation_rows"] = dict(rows=len(d), parents=len(par), found=int(d.found.sum()), hold_hit=int(d.hold_hit.sum()))
        keys |= par
    if name == "m":
        rx = np.load(W / "row_excl.npy")
        assert not rx[spec].any()
        roles.assert_upstream_sealed(rows=spec, keys=keys, where=f"p136 tab_m (fragnet sets + derivation parents)")
        out["sealed"] = "assert_upstream_sealed 通過 (rows = fragnet の学習 spectrum、keys = 正例・decoy・親)"
    for f in ("fragnet/stageA.npz", "fragnet/stageB.txt", "derivation/prior_tables.pkl"):
        if (res / f).exists():
            out[f"sha_{f}"] = sha(res / f)
    (EV / f"tab_check_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        assert sys.argv[1] in ("s", "m")
        build(sys.argv[1])
