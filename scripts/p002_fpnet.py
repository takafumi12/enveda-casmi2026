#!/usr/bin/env python3
"""PROP-002 #2: FPNet の out-of-fold 学習 (2 本) と query spectrum の logits 出力。

学習 fold (0-4) の group を group_id の偶奇で半分に分け (half 0 = 偶数、half 1 = 奇数)、half h の行で model h を学習。
学習行 (ranker 用) と T-iso の query は「自分の group を見ていない」model (= 自分と逆の half) の logits を使う。
J の query は 2 本の logits の平均 (どちらも J を見ていない)。
val = 学習 half 内の 2% の group (best-by-val 保存)。excluded_rows は学習・val から除く。

  CUDA_VISIBLE_DEVICES=1 .venv_gpu/bin/python scripts/p002_fpnet.py --half 0
  CUDA_VISIBLE_DEVICES=2 .venv_gpu/bin/python scripts/p002_fpnet.py --half 1
--half -1 (PROP-007): 提出用の 1 本を train 全体 (J を含む、excluded_rows だけ除く) で学習、val は --val-frac の group。出力 fpnet_full.*
出力: data/processed/p002/fpnet_h{half}.pt / fpnet_h{half}_logits.npy (query_spectra の一意 row 順、float16) / fpnet_h{half}.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.fpnet import ADDUCT_ID, FPNet, batchify  # noqa: E402
from casmi.fp import N_BITS, ecfp4_bits  # noqa: E402
from casmi.pool import SPLIT_DIR  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可


def _bits_one(s):
    from casmi.metric import strip_stereo_smiles

    b = ecfp4_bits(strip_stereo_smiles(s))
    return None if b is None else np.packbits(b, bitorder="little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", type=int, required=True, choices=[0, 1, -1],
                    help="0 / 1 = 学習 fold の偶奇 half (OOF)。-1 = 提出用の全 train 1 本 (PROP-007: fold 0-4 と J、excluded_rows だけ除く)")
    ap.add_argument("--val-frac", type=float, default=0.02, help="best-by-val に使う group の割合 (PROP-007 は 0.05)")
    ap.add_argument("--all-folds", action="store_true",
                    help="PROP-007: 偶奇 half を train 全体 (J を含む、excluded_rows だけ除く) で切る (提出用の 2-fold OOF)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="debug")
    ap.add_argument("--predict-only", action="store_true", help="学習済み .pt で query spectrum の logits だけ出し直す")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    tag = "fpnet_full" if a.half < 0 else f"fpnet_h{a.half}"

    st = Store()
    rows = pd.read_parquet(SPLIT_DIR / "rows.parquet")
    ex = pd.read_parquet(SPLIT_DIR / "excluded_rows.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "ionization_mode", "normalized_smiles"])
    if a.half < 0:  # 提出用: train 全体 (J を含む)
        ok = ~rows["row"].isin(ex["row"])
    else:
        in_scope = ~rows["row"].isin(ex["row"]) if a.all_folds else rows["fold"].isin(list("01234")) & ~rows["row"].isin(ex["row"])
        ok = in_scope & (rows["group_id"] % 2 == a.half)
    ok &= np.diff(st.off) > 0
    tr = rows[ok].merge(meta, on="row")
    # 構造ごとの ECFP4 (packed bytes)
    from multiprocessing import get_context
    smis = tr["normalized_smiles"].unique().tolist()
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16))) as p:
        res = p.map(_bits_one, smis, chunksize=2000)
    bad = sum(r is None for r in res)
    assert bad == 0, f"fingerprint 不能 {bad}"
    bit_of = dict(zip(smis, res))
    gids = tr["group_id"].unique()
    val_g = set(rng.choice(gids, max(int(len(gids) * a.val_frac), 1), replace=False).tolist())
    is_val = tr["group_id"].isin(val_g).to_numpy()
    tr_rows, va_rows = tr[~is_val], tr[is_val]
    if a.max_rows:
        tr_rows = tr_rows.sample(a.max_rows, random_state=a.seed)
        va_rows = va_rows.iloc[:5000]
    print(f"{tag}: 学習 {len(tr_rows):,} 行 / val {len(va_rows):,} 行 / 構造 {len(smis):,}", flush=True)

    def arrays(df):
        Y = np.stack([bit_of[s] for s in df["normalized_smiles"]])
        add = np.array([ADDUCT_ID.get(x, 0) for x in df["adduct"]], np.int64)
        pol = (df["ionization_mode"] == "positive").to_numpy(np.int64)
        return df["row"].to_numpy(np.int64), Y, add, pol

    TR, VA = arrays(tr_rows), arrays(va_rows)

    def make_batch(R, Y, add, pol, idx):
        rr = R[idx]
        mzs, its = zip(*[st.get(r) for r in rr])
        mz, it, mask = batchify(mzs, its)
        t = lambda x, dt=torch.float32: torch.as_tensor(x).to(dev, dtype=dt, non_blocking=True)  # noqa: E731
        y = np.unpackbits(Y[idx], axis=1, bitorder="little")[:, :N_BITS]
        return (t(mz), t(it), t(mask, torch.bool), t(st.precursor_mz[rr].astype(np.float32)),
                t(pol[idx], torch.long), t(add[idx], torch.long)), t(y)

    model = FPNet().to(dev)
    if a.predict_only:
        a.epochs = 0
        best = json.load(open(P002 / f"{tag}.json"))["best_val_bce"]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = max(a.epochs * (len(TR[0]) // a.bs), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    best, hist = (best if a.predict_only else float("inf")), []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(len(TR[0]))
        tl = []
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            x, y = make_batch(*TR, perm[i:i + a.bs])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(*x)
            loss = F.binary_cross_entropy_with_logits(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(loss.item())
        model.eval()
        vl = []
        with torch.no_grad():
            for i in range(0, len(VA[0]), 2048):
                x, y = make_batch(*VA, np.arange(i, min(i + 2048, len(VA[0]))))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(*x)
                vl.append(F.binary_cross_entropy_with_logits(out.float(), y, reduction="sum").item() / N_BITS)
        v = sum(vl) / len(VA[0])
        hist.append({"epoch": ep, "train_bce": float(np.mean(tl)), "val_bce": v, "sec": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if v < best:
            best = v
            torch.save(model.state_dict(), P002 / f"{tag}.pt")
    # query spectrum の logits (best model)
    model.load_state_dict(torch.load(P002 / f"{tag}.pt"))
    model.eval()
    qrows = np.sort(pd.read_parquet(P002 / "query_spectra.parquet")["row"].unique())
    qm = meta.set_index("row").loc[qrows]
    add = np.array([ADDUCT_ID.get(x, 0) for x in qm["adduct"]], np.int64)
    pol = (qm["ionization_mode"] == "positive").to_numpy(np.int64)
    out = np.zeros((len(qrows), N_BITS), np.float16)
    dummy = np.zeros((len(qrows), N_BITS // 8), np.uint8)
    with torch.no_grad():
        for i in range(0, len(qrows), 2048):
            idx = np.arange(i, min(i + 2048, len(qrows)))
            x, _ = make_batch(qrows, dummy, add, pol, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[idx] = model(*x).float().cpu().numpy().astype(np.float16)
    assert np.abs(out.astype(np.float32)).sum() > 0, "logits が全ゼロ"
    np.save(P002 / f"{tag}_logits.npy", out)
    np.save(P002 / "fpnet_logit_rows.npy", qrows)
    if a.predict_only:
        print("DONE (predict-only)", tag)
        return
    json.dump({"half": a.half, "best_val_bce": best, "hist": hist, "n_train": len(TR[0]), "n_val": len(VA[0]),
               "args": vars(a)}, open(P002 / f"{tag}.json", "w"), indent=1)
    print("DONE", tag, best)


if __name__ == "__main__":
    main()
