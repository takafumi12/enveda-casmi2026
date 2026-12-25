"""PROP-093: engine 2 の代表 spectrum (all・pos・neg の和、train の行番号) の MS2DS の埋め込み (正規化、fp16) と推定誤差を前計算する (R6)。
代表の選び方は engine 2 の build_index と同じ (row_p = inchikey14 の番号、p093_pairs と同じ)。前処理は engine の query と同じ
(precursor + 2 以下、最大で正規化)。実行時は engine 2 の rep の行がここに全部あることを attach が assert する (C6)。
出力: data/processed/p093/ms2ds/ref_emb.npz (rows int64, emb float16 (n, 500), err float32)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_embed_refs.py [--train <parquet> --out <npz>]
(--train・--out は §7 の切り分けで library を変えた comp 用。既定は本番の train と data/processed/p093/ms2ds/ref_emb.npz)
"""
import os, sys, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p093_pairs as PP  # noqa: E402

def main(train=None, out=None):
    t0 = time.time()
    train = train or PP.TRAIN
    out = out or os.path.join(PP.OUTD, "ms2ds", "ref_emb.npz")
    E, X = PP.load_engine()
    X.ST.clear(); X.ST.update(active=False, stub=False, ms2ds_dir=os.path.join(PP.OUTD, "ms2ds"))
    L = E.load_library(train)
    ik = pd.Series(L["ik"]); codes, _ = pd.factorize(ik)
    L["row_p"] = np.where(ik.isna().to_numpy(), -1, codes).astype(np.int64)
    I = E.build_index(L)
    rows = np.unique(np.concatenate([I[k]["rep"] for k in ("all", "pos", "neg")]))
    print(f"[embed] 代表 {len(rows):,} ({time.time()-t0:.0f}s)", flush=True)
    embs, errs = [], []
    B = 20000
    for i in range(0, len(rows), B):
        rr = rows[i:i + B]
        specs = []
        for r in rr:
            a_ = L["mz"][L["off"][r]:L["off"][r + 1]].astype(np.float32); b_ = L["it"][L["off"][r]:L["off"][r + 1]].astype(np.float32)
            k_ = a_ <= float(L["prec"][r]) + 2.0
            a_, b_ = a_[k_], b_[k_]
            specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
        raw = X._ms2ds_raw(specs, L["prec"][rr], L["pol"][rr])
        errs.append(X._ms2ds_err(raw))
        n = np.linalg.norm(raw, axis=1, keepdims=True); n[n == 0] = 1.0
        embs.append((raw / n).astype(np.float16))
        print(f"[embed] {i + len(rr):,}/{len(rows):,} ({time.time()-t0:.0f}s)", flush=True)
    emb = np.vstack(embs); err = np.concatenate(errs)
    assert np.isfinite(emb.astype(np.float32)).all() and np.isfinite(err).all() and emb.shape == (len(rows), 500)
    np.savez(out, rows=rows, emb=emb, err=err)
    print(f"[embed] 保存 {emb.shape} err q {np.quantile(err, [0.1, 0.5, 0.9]).round(4).tolist()} ({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    a = sys.argv
    main(a[a.index("--train") + 1] if "--train" in a else None, a[a.index("--out") + 1] if "--out" in a else None)
