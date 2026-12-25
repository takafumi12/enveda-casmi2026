"""PROP-093: mixer の学習の組 (query spectrum × 和集合の参照) を、engine 2 と同じ関数で作る (§2・設計レビュー R2 R2・R8)。

- engine 2 のソース (本線 + p093) を data/processed/p093/eng_src に書いて import し、load_library・build_index・clean・
  pv.search_shift_pre (cosine)・fp_and_mass (6,930 bit) をそのまま使う。代表の選び方は row_p (inchikey14 の番号) ごとで engine と同じ
- query = p093_queries の行 (train の行番号)。spectrum は compute_channels と同じ前処理 (precursor + 2 以下、最大で正規化)、
  target = pv.neutral_mass(precursor, adduct)。窓は 'all' と query の極性の index ('pos' / 'neg') の 2 つ
- 除く側 (keep_same=False): 参照の metric key = query の key を窓から除く (valid=False)。残す側: query と同じ行の代表だけ除く
  (同じ spectrum の自明な一致)。順位・百分位・上位との差は除いた後の集合で (p093.union_features)
- 正解 = query の構造と参照の構造の Tanimoto (engine の 6,930 bit)
- 埋め込み: --emb stub = p093.stub_embed (配線の検査専用) / real = 取得後 (data/processed/p093/ref_emb.npz と本物の推論)
出力: data/processed/p093/pairs_<membership>_<emb>.npz (X, y, gid, qi, idx, ref_row) と queries の表 (_q.parquet)、
      experiments/evidence/p093-pairs/pairs_<membership>_<emb>.json
usage: NUMBA_NUM_THREADS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p093_pairs.py --membership proxy --emb stub [--limit 300]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
OUTD = os.path.join(DATA, "processed/p093")
EV = os.path.join(ROOT, "experiments/evidence/p093-pairs")
TRAIN = os.path.join(DATA, "raw/train.parquet")
FP_BITS = os.path.join(DATA, "processed/kaggle_assets/casmi26-p026-b420-assets/coconut-casmi26-candidates/fp_bits.npy")
_E = {}


def load_engine():
    import p093_e2
    d = p093_e2.engine_dir(os.path.join(OUTD, "eng_src"))
    sys.path.insert(0, d)
    E = importlib.import_module("casmi_engine")
    X = importlib.import_module("p093")
    E.find = lambda n: FP_BITS if n == "fp_bits.npy" else (_ for _ in ()).throw(FileNotFoundError(n))
    return E, X


def _fp_worker(smi):
    if "E" not in _E:
        _E["E"], _ = load_engine()
    r = _E["E"].fp_and_mass(smi)
    return None if r is None else r[0]


def struct_fps(smis, workers):
    with get_context("fork").Pool(workers) as mp:
        res = mp.map(_fp_worker, list(smis), chunksize=200)
    nb = next(len(r) for r in res if r is not None)
    out = np.zeros((len(res), nb), np.uint8); ok = np.zeros(len(res), bool)
    for i, r in enumerate(res):
        if r is not None:
            out[i] = r; ok[i] = True
    return out, ok


def tanimoto(qfp, R):
    a = np.unpackbits(qfp)[:6930].astype(np.float32)
    B = np.unpackbits(R, axis=1)[:, :6930].astype(np.float32)
    inter = B @ a
    return inter / (a.sum() + B.sum(1) - inter + 1e-9)


def main(membership: str, emb: str, limit: int) -> None:
    t0 = time.time()
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    E, X = load_engine()
    import pv
    X.ST.clear(); X.ST.update(active=False, stub=(emb == "stub"), ms2ds_dir=os.path.join(OUTD, "ms2ds"))
    qs = pd.read_parquet(os.path.join(OUTD, f"queries_{membership}.parquet"))
    if limit:
        qs = qs.sample(n=limit, random_state=93).sort_values("row").reset_index(drop=True)
    L = E.load_library(TRAIN)
    n = len(L["prec"])
    ik = pd.Series(L["ik"])
    codes, _ = pd.factorize(ik)
    L["row_p"] = np.where(ik.isna().to_numpy(), -1, codes).astype(np.int64)
    I = E.build_index(L)
    rep_rows = np.unique(np.concatenate([I[k]["rep"] for k in ("all", "pos", "neg")]))
    print(f"[pairs] library {n:,}・代表 {len(rep_rows):,} ({time.time()-t0:.0f}s)", flush=True)
    # 行 → metric key (split_v2 の groups、normalized_smiles で引く)
    g = pd.read_parquet(os.path.join(DATA, "processed/splits/split_v2/groups.parquet"), columns=["normalized_smiles", "metric_key"])
    km = dict(zip(g.normalized_smiles, g.metric_key))
    key_row = np.array([km.get(s) for s in L["smi"]], dtype=object)
    assert pd.notna(key_row).mean() > 0.99
    assert (key_row[qs.row.to_numpy()] == qs.key.to_numpy()).all(), "query の key が train の行と食い違う"
    # 構造の FP (代表の構造 + query の構造)
    smi_rep = L["smi"][rep_rows]
    fp_rep, ok = struct_fps(smi_rep, workers)
    fpos = np.full(n, -1, np.int64); fpos[rep_rows[ok]] = np.flatnonzero(ok)
    fp_q, okq = struct_fps(L["smi"][qs.row.to_numpy()], workers)
    print(f"[pairs] FP 代表 {ok.mean():.4f}・query {okq.mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
    # 参照の埋め込み・推定誤差 (stub = 乱数射影 / real = p093_embed_refs.py の前計算、engine の実行時と同じ表)
    epos = np.full(n, -1, np.int64)
    if emb == "stub":
        specs_rep = [(L["mz"][L["off"][r]:L["off"][r + 1]], L["it"][L["off"][r]:L["off"][r + 1]]) for r in rep_rows]
        emb_rep = X.stub_embed(specs_rep, L["prec"][rep_rows], L["pol"][rep_rows]); err_rep = X.stub_err(specs_rep, None, None)
        epos[rep_rows] = np.arange(len(rep_rows))
    else:
        zr = np.load(os.path.join(OUTD, "ms2ds", "ref_emb.npz"))
        emb_rep, err_rep = zr["emb"], zr["err"]
        epos[zr["rows"]] = np.arange(len(zr["rows"]))
        assert (epos[rep_rows] >= 0).all(), "前計算の参照に無い代表 (C6)"
    lib = pq.read_table(TRAIN, columns=["ingest_lib"]).column(0).to_pylist()
    code = {x: i for i, x in enumerate(X.LIBS)}
    lib_row = np.array([code.get(x, -1) for x in lib], np.int8)
    tr = pq.read_table(TRAIN, columns=["adduct"]).column(0).to_pylist()
    npk_r = {k: np.diff(I[k]["roff"]).astype(np.float32) for k in ("all", "pos", "neg")}
    from pv import CFG
    Xs, ys, gid, qid, idxn, rrow = [], [], [], [], [], []
    qrec = []
    gi = 0
    for qi, q in enumerate(qs.itertuples()):
        r = int(q.row)
        if not okq[qi]:
            qrec.append(dict(qi=qi, skip="fp")); continue
        a_ = L["mz"][L["off"][r]:L["off"][r + 1]].astype(np.float32); b_ = L["it"][L["off"][r]:L["off"][r + 1]].astype(np.float32)
        k_ = a_ <= float(L["prec"][r]) + 2.0
        a_, b_ = a_[k_], b_[k_]
        spec = (a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_)
        qm, qp = E.clean(*spec)
        target = float(pv.neutral_mass(np.array([L["prec"][r]]), np.array([tr[r]]))[0])
        if not len(qm) or not np.isfinite(target):
            qrec.append(dict(qi=qi, skip="empty")); continue
        pol = int(L["pol"][r])
        e_q = float(X.est_err([spec], [L["prec"][r]], [pol])[0]); emb_q = X.embed([spec], [L["prec"][r]], [pol])[0]
        rec = dict(qi=qi, row=r, e_q=e_q, npk_q=len(qm))
        for name in ("all", "pos" if pol == 1 else "neg"):
            R = I[name]
            lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left")
            hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")
            if hi <= lo:
                continue
            shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
            c = pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift)
            rows_w = R["rep"][lo:hi]
            if q.keep_same:
                valid = rows_w != r
            else:
                valid = key_row[rows_w] != q.key
            valid &= fpos[rows_w] >= 0
            m = emb_rep[epos[rows_w]].astype(np.float32) @ emb_q
            ref = dict(nm=R["rep_nm"][lo:hi], npk=npk_r[name][lo:hi], pol=L["pol"][rows_w].astype(np.float32),
                       e=err_rep[epos[rows_w]], tims=L["tims"][rows_w], lib=lib_row[rows_w])
            u, F = X.union_features(c, m, valid, dict(npk=len(qm), pol=pol, e=e_q, target=target), ref)
            if not len(u):
                continue
            y = tanimoto(fp_q[qi], fp_rep[fpos[rows_w[u]]])
            same = key_row[rows_w[u]] == q.key
            rec[f"{name}_n"] = len(u); rec[f"{name}_same_in_union"] = bool(same.any())
            rec[f"{name}_same_c_rank"] = int(X.rank_desc(c, valid)[u][same].min()) if same.any() else 0
            Xs.append(F); ys.append(y.astype(np.float32)); gid.append(np.full(len(u), gi, np.int32)); qid.append(np.full(len(u), qi, np.int32))
            idxn.append(np.full(len(u), 0 if name == "all" else 1, np.int8)); rrow.append(rows_w[u]); gi += 1
        qrec.append(rec)
        if qi % 500 == 0:
            print(f"[pairs] {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)
    assert gi > 0, "組が 0"
    Xa = np.vstack(Xs); ya = np.concatenate(ys)
    assert np.isfinite(Xa).all() and np.isfinite(ya).all() and ya.max() > 0.5, "特徴か正解に欠け・正解の Tc が全部小さい"
    tag = f"{membership}_{emb}" + (f"_lim{limit}" if limit else "")
    np.savez(os.path.join(OUTD, f"pairs_{tag}.npz"), X=Xa, y=ya, gid=np.concatenate(gid), qi=np.concatenate(qid),
             idx=np.concatenate(idxn), ref_row=np.concatenate(rrow), feats=np.array(X.FEATS))
    qr = pd.DataFrame(qrec).drop(columns=["row"], errors="ignore")
    qout = qs.reset_index(drop=True).join(qr.set_index("qi"), how="left")
    qout.to_parquet(os.path.join(OUTD, f"pairs_{tag}_q.parquet"), index=False)
    os.makedirs(EV, exist_ok=True)
    rep = dict(tag=tag, n_query=len(qs), n_group=gi, n_pairs=len(ya), y_q=np.quantile(ya, [0.5, 0.9, 0.99]).round(3).tolist(),
               frac_y_ge_0_7=float((ya >= 0.7).mean()), skip=qr.skip.value_counts().to_dict() if "skip" in qr else {},
               keep_same_in_union=float(qout[qout.keep_same]["all_same_in_union"].mean()) if "all_same_in_union" in qout else None,
               exclude_same_in_union=float(qout[~qout.keep_same]["all_same_in_union"].mean()) if "all_same_in_union" in qout else None,
               secs=round(time.time() - t0))
    json.dump(rep, open(os.path.join(EV, f"pairs_{tag}.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rep, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--membership", choices=["proxy", "real"], required=True)
    ap.add_argument("--emb", choices=["stub", "real"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.membership, a.emb, a.limit)
