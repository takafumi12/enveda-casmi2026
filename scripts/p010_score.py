#!/usr/bin/env python3
"""PROP-010: 特徴表を ranker で採点し、分子 × 候補の順位表 (eval_panels.py の --arm 形式) を書き出す。

--mode aprime : A' の特徴表 (pool_v1)。J は強制挿入行を除く (J-c1 の jc1_reference は残す)、T-alt・学習行は
                自 group の構造のうち COCONUT に無いものを除く (fold 内自然被覆)。p006_a_lists と同じ規則
--mode m1     : M1 の特徴表 (候補は作る段で自然被覆 + PubChem 済み)。そのまま採点
--mode m1pc   : M1 の特徴表から PubChem の行を除いて採点 (M1\\PC、§2.1 B1)
行を除いた query は query 内の相対特徴 (`*_rk` / `*_gap` / `n_cand`) を同じ式で計算し直す
(除かない query では元の値と一致することを assert)。
source: forced / train_folds / coconut_2026-10 / jc1_reference / pubchem (M1 で PubChem から入った行)。
出力: <out>/<抽出>/cands_s<seed>.parquet  qid / key / pos / source (+ s)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from p006_a_lists import relative_features  # noqa: E402

from casmi.channels.features import MAIN  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
EVAL_SETS = ["J-np", "J-alt", "J-c1", "J-e180", "T-alt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", action="append", required=True, help="抽出名:特徴表の dir")
    ap.add_argument("--queries", action="append", required=True, help="query 表 (複数可。qid で結合)")
    ap.add_argument("--booster-dir", required=True)
    ap.add_argument("--mode", required=True, choices=["aprime", "m1", "m1pc"])
    ap.add_argument("--pool-dir", default=str(ROOT / "data/processed/candidate_db/pool_v1"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--sets", default=",".join(EVAL_SETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = pd.read_parquet(Path(a.pool_dir) / "pool.parquet", columns=["pidx", "key", "j_group"])
    assert (pool["pidx"].to_numpy() == np.arange(len(pool))).all()
    key, jg = pool["key"].to_numpy(), pool["j_group"].to_numpy()
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold", "group_id"])
    train = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    own = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    q = pd.concat([pd.read_parquet(p) for p in a.queries]).drop_duplicates("qid").set_index("qid")
    sets = a.sets.split(",")
    for spec in a.feat:
        t, d = spec.split(":", 1)
        f = pd.read_parquet(Path(d) / "features_molecule.parquet")
        st = q["set"].reindex(f["qid"]).to_numpy()
        assert not pd.isna(st).any(), "query 表に無い qid が特徴表にある"
        f = f[np.isin(st, sets)].reset_index(drop=True)
        st = q["set"].reindex(f["qid"]).to_numpy()
        k = key[f["pidx"].to_numpy()]
        is_j = pd.Series(st).str.startswith("J-").to_numpy()
        pc_path = Path(d) / "pc_rows.parquet"
        is_pc = np.zeros(len(f), bool)
        if a.mode != "aprime":
            pc = pd.read_parquet(pc_path)
            is_pc = pd.MultiIndex.from_frame(f[["qid", "pidx"]]).isin(pd.MultiIndex.from_frame(pc[["qid", "pidx"]]))
            assert is_pc.any(), "PubChem の行が 1 行も無い (配線を疑う)"
        drop = np.zeros(len(f), bool)
        forced = (jg[f["pidx"].to_numpy()] >= 0) & ~is_pc
        is_c1 = (st == "J-c1") & forced & pd.Series(k).isin(jc1_keys).to_numpy()
        if a.mode == "aprime":
            gid = q["group_id"].reindex(f["qid"]).to_numpy()
            own_rm = np.array([(not j) and (kk in own.get(int(gg), ())) and (kk not in coco)
                               for j, kk, gg in zip(is_j, k, gid)])
            drop = (is_j & forced & ~is_c1) | own_rm
        elif a.mode == "m1pc":
            drop = is_pc
        else:
            assert not (is_j & forced & ~is_c1).any(), "M1 の J の候補に強制挿入行が残っている"
        changed = set(f.loc[drop, "qid"])
        f2 = relative_features(f[~drop]) if drop.any() else f
        if drop.any():
            same = ~f2["qid"].isin(changed)
            orig = f[~drop][same.to_numpy()]
            cols = ["n_cand"] + [m + s for m in MAIN for s in ("_rk", "_gap")]
            bad = max(float(np.nanmax(np.abs(orig[c].to_numpy() - f2.loc[same, c].to_numpy()))) for c in cols) if same.any() else 0.0
            assert bad < 1e-6, f"相対特徴の再計算が元と一致しない ({bad})"
        k2 = key[f2["pidx"].to_numpy()]
        pc2 = is_pc[~drop] if drop.any() else is_pc
        c1_2 = is_c1[~drop] if drop.any() else is_c1
        fo2 = forced[~drop] if drop.any() else forced
        src = np.where(pc2, "pubchem", np.where(c1_2, "jc1_reference", np.where(
            fo2, "forced", np.where(pd.Series(k2).isin(train).to_numpy(), "train_folds", "coconut_2026-10"))))
        all_q = sorted(set(q.index[q["set"].isin(sets if t == "t0" else ["J-alt"])]))
        out = Path(a.out) / t
        out.mkdir(parents=True, exist_ok=True)
        for s in [int(x) for x in a.seeds.split(",")]:
            b = lgb.Booster(model_file=str(Path(a.booster_dir) / f"model_s{s}.txt"))
            c = f2[["qid", "pidx"]].assign(s=b.predict(f2[b.feature_name()], num_iteration=b.best_iteration),
                                           source=src, key=k2)
            c = c.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
            c["pos"] = c.groupby("qid").cumcount() + 1
            empty = sorted(set(all_q) - set(c["qid"]))
            ph = pd.DataFrame({"qid": empty, "pidx": -1, "s": np.nan, "pos": 0, "key": None, "source": "train_folds"})
            c = pd.concat([c, ph], ignore_index=True)
            c[["qid", "key", "pos", "source", "s"]].to_parquet(out / f"cands_s{s}.parquet", index=False)
            print(t, s, f"分子 {c['qid'].nunique():,} / 行を除いた分子 {len(changed):,} / 候補 0 {len(empty)} / "
                  f"PubChem 行 {int((c['source'] == 'pubchem').sum()):,}", flush=True)


if __name__ == "__main__":
    main()
