"""PROP-003 §2 #4: forward 予測と query spectrum の類似度 (.venv、外部コードなし)。

規則 (事前登録):
  - 予測 1 本 = 同 m/z (4 桁丸め) の強度を合算 → 最大 1 に正規化。合成 CE は CE 成分ごとの予測を強度和 → 最大 1 に再正規化
  - 照合前に予測・実測とも pp_v1 (実測は store の pp_v1 済み、予測は query の precursor_mz で pp_v1 を掛ける)
  - 類似度 = A の library チャネルと同じ半 bin 2 格子の max cosine (fragment)
  - 分子単位 = 予測が得られた spectrum の平均。予測が 1 本も無ければ NaN
出力: data/processed/p003/sims_spec.parquet (spectrum 単位) / sims.parquet (分子単位、p003_eval.py の入力)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.channels.spectral import OFFSETS, build_matrix, cosine_2grid
from casmi.spectra import Store, preprocess

ROOT = Path(__file__).resolve().parents[1]
P003 = ROOT / "data/processed/p003"


def norm_pred(mz, it):
    mz = np.round(np.asarray(mz, np.float64), 4)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return mz, it
    u, inv = np.unique(mz, return_inverse=True)
    s = np.zeros(len(u)); np.add.at(s, inv, it)
    return u, s / s.max()


def combine(parts):
    """CE 成分の予測 [(mz, it), ...] → 強度和 → 最大 1。"""
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([p[0] for p in parts]); it = np.concatenate([p[1] for p in parts])
    u, inv = np.unique(mz, return_inverse=True)
    s = np.zeros(len(u)); np.add.at(s, inv, it)
    return u, s / s.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="glacier,iceberg")
    ap.add_argument("--tag", default="", help="事後の追加測定 (fwd_req{tag}・pred_{model}{tag}.parquet を追加で読む)")
    a = ap.parse_args()
    req = pd.read_parquet(P003 / f"fwd_req{a.tag}.parquet")
    store = Store()
    out = []
    for model in a.models.split(","):
        pf = P003 / f"pred_{model}.parquet"
        if not (Path(str(pf) + ".done")).exists():
            print(f"{model}: 予測が未完了 (.done 無し) → skip")
            continue
        pred = pd.read_parquet(pf)
        if a.tag:
            pf2 = P003 / f"pred_{model}{a.tag}.parquet"
            assert Path(str(pf2) + ".done").exists(), f"{pf2} が未完了"
            pred = pd.concat([pred, pd.read_parquet(pf2)], ignore_index=True)
        pm = {j: norm_pred(m, i) for j, m, i in zip(pred["job"], pred["mz"], pred["it"]) if m is not None}
        assert len(pm) > 0
        tag = {"glacier": "gl", "iceberg": "ice"}[model]
        for (qid, row), g in req.groupby(["qid", "row"], sort=False):
            qm, qi = store.get(int(row))
            prec = float(store.precursor_mz[int(row)])
            keys = []
            mats_mz, mats_it, lens = [], [], []
            for (pidx, variant), h in g.groupby(["pidx", "variant"], sort=False):
                parts = [pm[j] for j in h["job"] if j in pm]
                if len(parts) < len(h):          # CE 成分の一部でも欠ければ予測失敗扱い
                    keys.append((pidx, variant, False, bool(h["ce_missing"].iloc[0]))); continue
                m, i = combine(parts)
                m, i = preprocess(m, i, prec)
                keys.append((pidx, variant, True, bool(h["ce_missing"].iloc[0])))
                mats_mz.append(m); mats_it.append(i); lens.append(len(m))
            sims = np.full(len(keys), np.nan)
            if lens and len(qm):
                off = np.zeros(len(lens) + 1, np.int64); off[1:] = np.cumsum(lens)
                mz = np.concatenate(mats_mz) if mats_mz else np.zeros(0, np.float32)
                it = np.concatenate(mats_it) if mats_it else np.zeros(0, np.float32)
                pr = np.full(len(lens), prec)
                Rs = {o: build_matrix(mz, it, off, pr, False, o) for o in OFFSETS}
                s = cosine_2grid(Rs, [qm], [qi], [prec], False)[:, 0]
                okk = [k for k in range(len(keys)) if keys[k][2]]
                sims[okk] = s
            elif lens and not len(qm):
                okk = [k for k in range(len(keys)) if keys[k][2]]
                sims[okk] = 0.0              # query が pp_v1 で空 → 0 (A の library チャネルと同じ扱い)
            for (pidx, variant, ok, cem), sv in zip(keys, sims):
                out.append((qid, int(row), int(pidx), variant, tag, float(sv), cem))
    ss = pd.DataFrame(out, columns=["qid", "row", "pidx", "variant", "model", "sim", "ce_missing"])
    assert len(ss) and np.isfinite(ss["sim"]).any(), "類似度が全て NaN"
    ss.to_parquet(P003 / f"sims_spec{a.tag}.parquet", index=False)
    mol = ss.groupby(["qid", "pidx", "model", "variant"]).agg(sim=("sim", "mean"), n_spec=("sim", lambda x: int(np.isfinite(x).sum())))
    mol.reset_index().to_parquet(P003 / f"sims{a.tag}.parquet", index=False)
    print(ss.groupby(["model", "variant"])["sim"].describe())


if __name__ == "__main__":
    main()
