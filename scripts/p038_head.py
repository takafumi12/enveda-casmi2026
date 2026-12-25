#!/usr/bin/env python3
"""PROP-038 D0 / D1: DreaMS の precursor token → 6,930 bit FP の head を F100 と同じ学習行で学習し、query spectrum の logits を出す。

学習行 = scripts/p008_fpnet.py の Data(half=-1, val_frac=0.02, seed=7) (F100 s7 と同じ行・同じ val、drop_j_keys=False) のうち
DreaMS を付けられる行 (data/processed/p038/row2idx.npy ≥ 0 = 正イオン・precursor ≤ 1000・peak あり)。
損失は FPNet と同じ BCE + 同窓 63 decoy (一様) の softmax CE (f·z を例内で中心化して /√nbits)。
head = LayerNorm(1024 ‖ adduct one-hot 26 ‖ 装置 one-hot 5 ‖ CE/100) → 2048 → 2048 → 6930 (ReLU、dropout 0.1)。

  --arm d0: 凍結の埋め込み (emb_ssl.npy) を入力。30,000 step・bs 256・lr 3e-4 (wd 0.01)・warmup 1,000 → cosine (下限 2%)、最終 step
  --arm d1: DreaMS 本体も学習 (spec100.npy を入力)。1 epoch・bs 64・lr 本体 3e-5 / head 3e-4・warmup 1,000 → cosine・bf16、最終 step
val (2,000 step ごと): val 行から固定 2,048 本、一様 63 decoy (固定乱数)、hard-neg top-1 と BCE。arm の選択はこの値で (§2.2 B3)。
出力: data/processed/p038/head/<arm>_s<seed>.{pt,json} / logits_<arm>_s<seed>.npy (float16 [len(query_spectra), 6930]、
      DreaMS を付けない行は NaN) と同名 .json (付けた行・付けない行の数)

  CUDA_VISIBLE_DEVICES=3 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p038_head.py --arm d0 --seed 0
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.channels.pubfp import ADDUCTS, N_BITS_PUB  # noqa: E402
from p008_fpnet import Data  # noqa: E402

P = ROOT / "data/processed/p038"
OUT = P / "head"
N_AD, N_INS = len(ADDUCTS), 5


def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from casmi import dreams as dm

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["d0", "d1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="0 = 既定 (d0 30,000 / d1 1 epoch)")
    ap.add_argument("--epochs", type=float, default=1.0, help="d1 の epoch 数 (延長は val の規則で 2 のみ)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--half", type=int, default=-1, choices=[-1, 0, 1],
                    help="PROP-039: OOF の half (Data(half, 0.02, 7)、oof_salt 0 = A' と同じ分割)。-1 = 学習 fold 全量 (既定、PROP-038)")
    ap.add_argument("--smoke", action="store_true", help="少ない step で配線だけ確かめる (出力名に _smoke)")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.arm}_s{a.seed}" + (f"_h{a.half}" if a.half >= 0 else "") + a.tag + ("_smoke" if a.smoke else "")
    K, LAM = 63, 1.0
    bs = 256 if a.arm == "d0" else 64

    D = Data(a.half, 0.02, 7)
    row2idx = np.load(P / "row2idx.npy")
    okr = row2idx[D.row] >= 0
    tr = D.tr[okr[D.tr]]
    va = D.va[okr[D.va]]
    steps = a.steps or (30000 if a.arm == "d0" else int(math.ceil(a.epochs * len(tr) / bs)))
    if a.smoke:
        steps = 300
    print(f"学習行 {len(tr):,} / val {len(va):,} (DreaMS 不可で除いた行 学習 {len(D.tr) - len(tr):,}・val {len(D.va) - len(va):,}) "
          f"steps {steps:,} bs {bs}", flush=True)
    assert len(tr) > (1_000_000 if a.half < 0 else 400_000) and len(va) > (10_000 if a.half < 0 else 4_000)

    if a.arm == "d0":
        X = np.load(P / "emb_ssl.npy")
        assert X.shape[0] == row2idx.max() + 1
    else:
        X = np.load(P / "spec100.npy")
    PFP = torch.from_numpy(np.unpackbits(D.pfp_packed, axis=1)[:, :N_BITS_PUB]).to(dev)
    del D.pfp_packed

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            din = dm.D_MODEL + N_AD + N_INS + 1
            self.norm = nn.LayerNorm(din)
            self.mlp = nn.Sequential(nn.Linear(din, 2048), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2048, 2048), nn.ReLU(),
                                     nn.Dropout(0.1), nn.Linear(2048, N_BITS_PUB))

        def forward(self, h, ad, ins, ce):
            m = torch.cat([h.float(), F.one_hot(ad, N_AD).float(), F.one_hot(ins, N_INS).float(), (ce / 100.0).unsqueeze(-1)], -1)
            return self.mlp(self.norm(m))

    head = Head().to(dev)
    bb = None
    if a.arm == "d1":
        bb = dm.load_ssl(str(ROOT / "data/external/dreams/hf/ssl_model.ckpt")).to(dev)
        bb.train()
        groups = [{"params": [p for p in bb.parameters() if p.requires_grad], "lr": 3e-5, "base": 3e-5},
                  {"params": head.parameters(), "lr": 3e-4, "base": 3e-4}]
    else:
        groups = [{"params": head.parameters(), "lr": 3e-4, "base": 3e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.98))
    warm = 1000

    def lr_mult(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(1, steps - warm)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    def T(x, dt=None):
        t = torch.as_tensor(np.asarray(x), device=dev)
        return t if dt is None else t.to(dt)

    def fwd(ids):
        rr = D.row[ids]
        xi = row2idx[rr]
        assert (xi >= 0).all()
        x = T(X[xi])
        if bb is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = bb(x)[:, 0]
        else:
            h = x
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = head(h, T(D.ad[rr], torch.long), T(D.ins[rr], torch.long), T(D.ce[rr], torch.float32))
        return z.float()

    def scores(z, cand):
        raw = torch.bmm(PFP[cand].float(), z.unsqueeze(-1)).squeeze(-1)
        return (raw - raw.mean(1, keepdim=True)) / math.sqrt(N_BITS_PUB)

    vrng = np.random.default_rng(8)
    vids = vrng.choice(va, size=2048, replace=False)
    vcand = [np.concatenate([D.pos[vids[s:s + 128], None], D.negs(D.pos[vids[s:s + 128]], K, np.random.default_rng(s))], 1)
             for s in range(0, 2048, 128)]

    def validate():
        head.eval()
        if bb is not None:
            bb.eval()
        acc, bce, zs = [], [], []
        with torch.no_grad():
            for j, s in enumerate(range(0, 2048, 128)):
                ids = vids[s:s + 128]
                z = fwd(ids)
                bce.append(F.binary_cross_entropy_with_logits(z, PFP[T(D.pos[ids])].float()).item())
                acc.append((scores(z, T(vcand[j], torch.long)).argmax(1) == 0).float().mean().item())
                zs.append(z)
        head.train()
        if bb is not None:
            bb.train()
        z = torch.cat(zs)
        y = PFP[T(D.pos[vids])].float()
        p = torch.sigmoid(z)
        bins = torch.clamp((p * 10).long(), max=9)
        ece = sum(((bins == b).float() * (p - y)).sum().abs().item() for b in range(10)) / p.numel()
        return float(np.mean(acc)), float(np.mean(bce)), {"logit_sd": z.std().item(), "ece": ece}

    rng = np.random.default_rng(a.seed)
    nrng = np.random.default_rng([a.seed, 1])
    order = rng.permutation(tr)
    t0, hist, run = time.time(), [], {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_mult(step)
        if a.arm == "d1":  # epoch を順に回る (1 epoch = 全学習行を 1 回)
            s0 = (step * bs) % len(order)
            ids = order[s0:s0 + bs]
            if len(ids) < bs:
                ids = np.concatenate([ids, order[:bs - len(ids)]])
        else:
            ids = rng.choice(tr, size=bs, replace=False)
        pos = D.pos[ids]
        z = fwd(ids)
        lb = F.binary_cross_entropy_with_logits(z, PFP[T(pos)].float())
        cand = T(np.concatenate([pos[:, None], D.negs(pos, K, nrng)], 1), torch.long)
        sc = scores(z, cand)
        lc = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=dev))
        loss = lb + LAM * lc
        assert torch.isfinite(loss), f"step {step}: 非有限の loss"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        run["b"] += lb.item()
        run["c"] += lc.item()
        run["acc"] += (sc.argmax(1) == 0).float().mean().item()
        run["n"] += 1
        if step % 200 == 0:
            el = time.time() - t0
            n = max(run["n"], 1)
            print(f"step {step} bce {run['b'] / n:.4f} ctr {run['c'] / n:.4f} top1 {run['acc'] / n:.3f} "
                  f"lr×{lr_mult(step):.3f} {el:.0f}s {(step + 1) * bs / max(el, 1):.0f} spec/s", flush=True)
            run = {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
        if (step + 1) % a.val_every == 0 or step + 1 == steps:
            va_acc, va_bce, cal = validate()
            hist.append({"step": step + 1, "val_hardneg_top1": va_acc, "val_bce": va_bce, **cal, "sec": round(time.time() - t0)})
            print(f"  VAL step {step + 1} bce {va_bce:.4f} hardneg-top1 {va_acc:.4f} {cal}", flush=True)
    torch.save({"head": head.state_dict(), "backbone": bb.state_dict() if bb is not None else None, "step": steps},
               OUT / f"{name}.pt")
    meta = {"name": name, "args": vars(a), "steps": steps, "bs": bs, "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_train_dropped_no_dreams": int(len(D.tr) - len(tr)), "hist": hist, "final_val_hardneg_top1": hist[-1]["val_hardneg_top1"]}

    # query spectrum の logits (DreaMS を付けない行は NaN)
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    qi = row2idx[qs["row"].to_numpy()]
    ok = np.nonzero(qi >= 0)[0]
    L = np.full((len(qs), N_BITS_PUB), np.nan, np.float16)
    meta_pp = np.load(ROOT / "data/processed/p008/pp_pub.npz")
    ad, ins, ce = meta_pp["ad"].astype(np.int64), meta_pp["ins"].astype(np.int64), meta_pp["ce"]
    head.eval()
    if bb is not None:
        bb.eval()
    with torch.no_grad():
        for s in range(0, len(ok), 512):
            k = ok[s:s + 512]
            rr = qs["row"].to_numpy()[k]
            x = T(X[qi[k]])
            if bb is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = bb(x)[:, 0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = head(x, T(ad[rr], torch.long), T(ins[rr], torch.long), T(ce[rr], torch.float32))
            L[k] = z.float().cpu().numpy().astype(np.float16)
    assert np.isfinite(L[ok].astype(np.float32)).all() and np.abs(L[ok].astype(np.float32)).sum() > 0
    np.save(P / f"logits_{name}.npy", L)
    meta["query_logits"] = {"n_rows": int(len(qs)), "n_with_dreams": int(len(ok)), "n_without": int(len(qs) - len(ok))}
    json.dump(meta, open(OUT / f"{name}.json", "w"), indent=1)
    print(f"DONE p038 head {name} val top1 {meta['final_val_hardneg_top1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
