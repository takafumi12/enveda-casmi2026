"""PROP-136 段 1: 模擬の問い (simulate_v1ctx.py) の根を tab_<name> に足し、入口の件数を確かめる。

README §2.3 Step 1: bank = 予測器 A、model view = A・B・D (MODELS_FE は相対 path の決め打ち)。
  R_s: work/fpnet_a.pt <- fpnet_s_a.pt, work/fpnet_b.pt <- fpnet_s_b.pt,
       work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt <- dreams_d_s.pt
  R_m: fpnet_m_a_lastema.pt・fpnet_m_b_lastema.pt・dreams_d_m.pt (R_m は最後の EMA、§2.1)
  両方: work/train_fp_sel.npy <- casmi26-v2-pool/train_fp_sel.npy (train の構造の FP、pool の並びに依らない)

  .venv/bin/python scripts/p136/prep_sim.py s           (根に link を張り、問いの構造の数と key の当たりを数える)
  .venv/bin/python scripts/p136/prep_sim.py m <sids.txt>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = Path("/path/to/enveda/data")
P = (DATA / "processed" / "p136").resolve()
V2 = (DATA / "external" / "pub420" / "ds" / "casmi26-v2-pool").resolve()
V4B_AS = (DATA / "external" / "pub420" / "ds" / "casmi26-v4b-models" / "code" / "fe_v4" / "res" / "analog_struct").resolve()
EV = REPO / "experiments" / "evidence" / "p136-s1"
SIM_FOLDS = ["np", "nplib", "syn", "plusk"]

MODELS = {
    "s": {"fpnet_a.pt": P / "fpnet" / "fpnet_s_a.pt", "fpnet_b.pt": P / "fpnet" / "fpnet_s_b.pt",
          "analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt": P / "dreams" / "dreams_d_s.pt"},
    "m": {"fpnet_a.pt": P / "fpnet" / "fpnet_m_a_lastema.pt", "fpnet_b.pt": P / "fpnet" / "fpnet_m_b_lastema.pt",
          "analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt": P / "dreams" / "dreams_d_m.pt"},
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def link(src: Path, dst: Path):
    src = Path(src).resolve()
    assert src.exists(), src
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def main(name: str, sids_file: str | None):
    W = P / f"tab_{name}" / "work"
    assert (W / "pool_meta.parquet").exists(), W
    info = dict(name=name, models={})
    for rel, src in MODELS[name].items():
        link(src, W / rel)
        info["models"][rel] = dict(src=str(src), sha256=sha(src))
    link(V2 / "train_fp_sel.npy", W / "train_fp_sel.npy")
    # analog_struct の train_* は決定的で P と同じ bytes (p136-p-assets) → v4b-models の物を link (build_feats が読む)
    AS = W / "analysis" / "fe_v4" / "res" / "analog_struct"
    for f in sorted(V4B_AS.glob("train_*.npy")):
        link(f, AS / f.name)
    info["analog_struct_train"] = sorted(f.name for f in V4B_AS.glob("train_*.npy"))
    assert len(info["analog_struct_train"]) == 7, info["analog_struct_train"]
    info["train_fp_sel_sha256"] = sha(V2 / "train_fp_sel.npy")

    st = pd.read_parquet(W / "train_structs.parquet", columns=["sid", "key"])
    pm = pd.read_parquet(W / "pool_meta.parquet", columns=["key", "train_sid"])
    tfp = np.load(W / "train_fp_sel.npy", mmap_mode="r")
    assert tfp.shape[0] == len(st), (tfp.shape, len(st))
    key2pid = dict(zip(pm.key.to_numpy(), range(len(pm))))
    assert len(key2pid) == len(pm)                                   # pool の key は一意
    # pool の train_sid は train_structs の sid と同じ構造を指す (engine の analog・lib の引き)
    ts = pm.train_sid.to_numpy()
    m = ts >= 0
    info["pool_train_sid_n"] = int(m.sum())
    info["pool_train_sid_key_mismatch"] = int((st.key.to_numpy()[ts[m]] != pm.key.to_numpy()[m]).sum())
    if name == "s":
        sp = pd.read_parquet(W / "split.parquet")
        sids = np.sort(sp[sp.fold.isin(SIM_FOLDS)].sid.to_numpy())
        info["fold_counts"] = sp[sp.fold.isin(SIM_FOLDS)].fold.value_counts().to_dict()
    else:
        sids = np.array(sorted(int(x) for x in Path(sids_file).read_text().split()), np.int64)
    skey = st.key.to_numpy()
    hit = np.array([skey[s] in key2pid for s in sids])
    info.update(n_sids=int(len(sids)), truth_in_pool=int(hit.sum()), truth_missing=[int(s) for s in sids[~hit]][:20])
    meta_sid = pd.read_parquet(W / "spec_meta.parquet", columns=["sid"]).sid.to_numpy()
    nspec = np.bincount(meta_sid, minlength=len(st))
    info["sids_without_spectra"] = int((nspec[sids] == 0).sum())
    if name == "s":
        assert len(sids) == 5350, len(sids)
    assert info["pool_train_sid_key_mismatch"] == 0, info["pool_train_sid_key_mismatch"]
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"prep_sim_{name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
