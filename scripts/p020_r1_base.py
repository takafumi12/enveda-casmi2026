#!/usr/bin/env python3
"""PROP-020 F100+R1: A' 側の順位表 (R0・R1 の基準と同じ作り方) を F100×2 の特徴で作る。

  identity: p010_score.py --mode aprime を A' の特徴で回した <tmp> が data/processed/p016/base_j と全行一致するか
  bag     : seed ごとの表 (<src>/<抽出>/cands_s{0-4}.parquet、s 列つき) を scripts/p016_build_arm.py の base_table と同じ規則で
            5 本平均 1 本に → <out>/<抽出>/cands_s0.parquet (R0・R1 の基準 data/processed/p016/judge/base と同じ形)
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_r1_base.py identity --src <tmp>
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_r1_base.py bag --src data/processed/p020/base_f100 --out data/processed/p020/base_f100_bag
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed"
SETS = {"t0": ["J-alt", "J-np", "J-c1"], "t101": ["J-alt"], "t102": ["J-alt"]}


def bag_table(src: Path, ex: str, qids: set) -> pd.DataFrame:
    """scripts/p016_build_arm.py の base_table と同じ (root だけ引数)。"""
    cs = [pd.read_parquet(src / ex / f"cands_s{s}.parquet") for s in range(5)]
    allc = pd.concat(cs)
    allc = allc[allc["qid"].isin(qids)]
    real = allc[allc["pos"] > 0]
    assert (real.groupby(["qid", "key"]).size() == 5).all(), "seed 間で候補が揃っていない"
    m = real.groupby(["qid", "key"], sort=False).agg(s=("s", "mean"), source=("source", "first")).reset_index()
    m = m.sort_values(["qid", "s", "key"], ascending=[True, False, True])
    m["pos"] = m.groupby("qid").cumcount() + 1
    empty = sorted(qids - set(m["qid"]))
    ph = pd.DataFrame({"qid": empty, "key": None, "pos": 0, "source": "train_folds"})
    return pd.concat([m[["qid", "key", "pos", "source"]], ph], ignore_index=True)


def same(a: pd.DataFrame, b: pd.DataFrame, cols) -> bool:
    a = a.sort_values(["qid", "pos"]).reset_index(drop=True)
    b = b.sort_values(["qid", "pos"]).reset_index(drop=True)
    if len(a) != len(b):
        return False
    return all((a[c].astype(str).fillna("<na>").to_numpy() == b[c].astype(str).fillna("<na>").to_numpy()).all() for c in cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["identity", "bag"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    src = Path(a.src)
    q = pd.read_parquet(P / "p002/queries.parquet")
    if a.step == "identity":
        bad = []
        for ex in SETS:
            for s in range(5):
                x = pd.read_parquet(src / ex / f"cands_s{s}.parquet")
                y = pd.read_parquet(P / "p016/base_j" / ex / f"cands_s{s}.parquet")
                if not same(x, y, ["qid", "key", "pos", "source"]):
                    bad.append(f"{ex}/s{s}")
            qids = set(q.loc[q["set"].isin(SETS[ex]), "qid"])
            if not same(bag_table(src, ex, qids), pd.read_parquet(P / "p016/judge/base" / ex / "cands_s0.parquet"),
                        ["qid", "key", "pos", "source"]):
                bad.append(f"{ex}/bag")
        assert not bad, f"A' の作り直しが p016 の基準と一致しない: {bad}"
        print("identity: p010_score aprime (A' の特徴) = p016/base_j (5 seed × 3 抽出) と p016/judge/base (bag) に全行一致")
    else:
        out = Path(a.out)
        for ex in SETS:
            qids = set(q.loc[q["set"].isin(SETS[ex]), "qid"])
            b = bag_table(src, ex, qids)
            (out / ex).mkdir(parents=True, exist_ok=True)
            b.to_parquet(out / ex / "cands_s0.parquet", index=False)
            print(ex, f"分子 {b['qid'].nunique():,}", flush=True)


if __name__ == "__main__":
    main()
