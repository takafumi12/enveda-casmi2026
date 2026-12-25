#!/usr/bin/env python3
"""PROP-134 段 1: fragnet の表 (sets・derivation) を測る版 up1 で作るための S1 の dir (.venv、CPU 1 分)。

data/processed/p134/fn_up1/s1/ に
- pool_mkeys.npy・pool_skel.npy: p103 の p102s1_v1 (今の jh と同じ pool_v1 の並び) へのリンク
- exclude_keys.parquet: roles_v1 の excl_keys (列名を p102_s1_fragnet・p102_s1_derivation が読む metric_key に)。今の jh の
  J ∪ H ∪ 読む panel の正解を置き換える (J は戻す、E180・MB32・MB116 の正解は excl_keys の guard_external で外す)
- row_excl.npy: fragnet の SPEC (p042 の mb116 の work、train の全行と同じ並び) の行ごとの除外 (spectra.excl != '')
を作る。p102_s1_fragnet.py --ver jh は S1 に row_excl.npy があれば行を外し、封印の器を呼ぶ。出力は P103_TAB=p134/fn_up1/tables の jh/
(版の名前は jh のまま = 器の読む位置。中身は up1)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/fn_up1_prep.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.path.realpath(ROOT / "data")) / "processed"
SRC_S1 = DATA / "p103/s2/p102s1_v1"
SPEC = DATA / "p042/local/mb116/kroot/kaggle/working/work"
OUT = DATA / "p134/fn_up1/s1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("pool_mkeys.npy", "pool_skel.npy"):
        src = (SRC_S1 / f).resolve(); assert src.stat().st_size > 0, src
        dst = OUT / f
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    ek = pd.read_parquet(DATA / "splits/roles_v1/excl_keys.parquet")
    assert len(ek) > 10000 and ek.key.notna().all()
    ek.rename(columns={"key": "metric_key", "why": "src"}).to_parquet(OUT / "exclude_keys.parquet", index=False)
    meta = pd.read_parquet(SPEC / "spec_meta.parquet", columns=["precursor_mz", "adduct"])
    tm = pd.read_parquet(DATA / "train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    assert len(tm) == len(meta) and (tm.row.to_numpy() == np.arange(len(tm))).all()
    assert np.allclose(tm.precursor_mz.to_numpy(), meta.precursor_mz.to_numpy(), atol=1e-4) and (tm.adduct.to_numpy() == meta.adduct.to_numpy()).all()
    sp = pd.read_parquet(DATA / "splits/roles_v1/spectra.parquet", columns=["row", "excl"])
    assert (sp.row.to_numpy() == np.arange(len(sp))).all() and len(sp) == len(meta)
    rx = (sp.excl.fillna("") != "").to_numpy()
    np.save(OUT / "row_excl.npy", rx)
    old = pd.read_parquet(SRC_S1 / "exclude_keys.parquet")
    rep = dict(n_excl_keys=int(len(ek)), by_why=ek.why.value_counts().to_dict(), n_row_excl=int(rx.sum()),
               old_jh_keys=int(old.metric_key.nunique()), old_in_new=int(old.metric_key.isin(set(ek.key)).sum()),
               links={f: str((OUT / f).resolve()) for f in ("pool_mkeys.npy", "pool_skel.npy")})
    json.dump(rep, open(OUT / "prep.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
