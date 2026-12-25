#!/usr/bin/env python3
"""PROP-050 §2.2: F100 (fp_{view}_all_s{seed}) を Enveda の timsTOF の posnon を混ぜた batch で fine-tune する。

`p008_fpnet.Data(-1, 0.02, seed)` (F100 と同じ学習行・val の group・decoy pool) に、p050_data.py の Zenodo 版の spectrum を足す:
  S3  = 学習行のうち timsTOF (ins 0) の posnon (既存)
  NEW = S1 (train 構造の Zenodo だけの posnon、この seed の val の group は除く) ∪ S2pos (E180 の学習分の posnon)
  S2mh は anchor 側に足す (FTa のみ)。S2 の構造は pool_v1 に無いので、6,930 bit FP を計算して decoy pool に足し質量順に並べ直す
arm: ft0 (anchor 100%) / ftb (S3 25% + anchor 75%) / fta (S3 25% + NEW 12.5% + anchor 62.5%)。--data-seed で batch の順だけ替える (FT0′)
recipe (事前固定): 初期値 = F100、全 parameter、10k step、bs 256、AdamW (wd 0.01、β 0.9/0.98)、lr 3e-5、warmup 500 → cosine (下限 2%)、
  損失・decoy 63 本・aug は p008_fpnet と同じ。posnon (timsTOF) の行の merged view の peer は同じ構造の posnon (timsTOF) に限る (全 arm 共通)。
  最終 step の checkpoint を使う (best-by-val は使わない)。val (F100 と同じ 2% group・同じ 2,048 抽出) は 0・2k・…・10k step で記録
中止の記録 (§3): 6k・10k step の val top1 が開始時より 0.03 以上低ければ json の forgetting に記録 (学習は止めない)
出力: data/processed/p050/ft/fp_{view}_{arm}{tag}_s{seed}.{pt,json}
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/p050_ft.py --view single --seed 7 --arm fta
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

import p008_fpnet as P8  # noqa: E402
from casmi.channels.pubfp import ADDUCT_IX, MAX_PEAKS, N_BITS_PUB, build_net, ce_value, fingerprints_pub, instr_family, prep_peaks  # noqa: E402

P050 = ROOT / "data/processed/p050"
F100 = ROOT / "data/processed/p008/fpnet"
POSN = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+"]
FRAC = {"ft0": (0.0, 0.0), "ftb": (0.25, 0.0), "fta": (0.25, 0.125)}   # (S3, NEW) の batch 内の割合


class DataFT(P8.Data):
    """F100 の Data に Zenodo 版の spectrum を足し、posnon (timsTOF) の peer を posnon に限る。"""

    def __init__(self, seed: int, arm: str):
        super().__init__(-1, 0.02, seed)
        n0 = len(self.row)
        self.arm = arm
        posix = np.array([ADDUCT_IX[a] for a in POSN])
        r = self.row
        self.is_pos = (self.ins[r] == 0) & np.isin(self.ad[r], posix)          # 学習行の timsTOF posnon (= S3 の元)
        val_g = set(self.gid[self.is_val].tolist())
        g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["metric_key", "fold"])
        jk = set(g.loc[g.fold == "J", "metric_key"])
        e400 = set(pd.read_parquet(ROOT / "data/processed/p033/panels/e180_400/truth.parquet").key)
        Z = pd.read_parquet(P050 / "zen_spectra.parquet")
        Z = Z[Z.set.isin(["S1", "S2pos", "S2mh"] if arm == "fta" else [])].reset_index(drop=True)
        n_s1_val = int(((Z.set == "S1") & Z.group_id.isin(val_g)).sum())
        Z = Z[~((Z.set == "S1") & Z.group_id.isin(val_g))].reset_index(drop=True)
        assert not Z.key.isin(jk).any(), "学習に J の key"
        assert not Z.key.isin(e400).any(), "学習に e180_400 の key"
        assert not ((Z.set == "S1") & Z.group_id.isin(val_g)).any()
        self.stats = {"n_anchor_rows": int(len(self.tr)), "n_s3": int(self.is_pos[self.tr].sum()), "n_s1_val_removed": n_s1_val}
        if len(Z):
            # decoy pool に S2 の構造を足す (pool_v1 に無い構造)。質量順に並べ直し、既存の pos を付け替える
            bits = np.load(ROOT / "data/processed/p008/public/coco/fp_bits.npy")
            have = pd.Series(np.arange(len(self.pkey)), index=self.pkey)
            newk = Z.loc[~Z.key.isin(have.index), ["key"]].drop_duplicates("key")
            learned = pd.read_parquet(P050 / "e180_learned.parquet").set_index("key")
            assert newk.key.isin(learned.index).all(), "pool に無い構造は E180 の学習分だけのはず"
            smis = learned.loc[newk.key, "smiles"].tolist()
            fp_new = fingerprints_pub(smis, bits)
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt
            from casmi.pool import neutral_equiv_mass

            def nm(s):
                m = Chem.MolFromSmiles(s)
                return neutral_equiv_mass(ExactMolWt(m), Chem.GetFormalCharge(m))
            mass_new = np.array([nm(s) for s in smis])
            # 照合: 既存 pool の 20 構造で fingerprints_pub が pool_v1_fp6930 と同じか
            pv = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "mass"])
            chk = pv.set_index("key").loc[self.pkey[:20]]
            assert (fingerprints_pub(chk.smiles.tolist(), bits) == self.pfp_packed[:20]).all(), "FP の作り方が pool と違う"
            assert np.allclose([nm(s) for s in chk.smiles], self.pmass[:20], atol=1e-3), "質量の作り方が pool と違う"
            key_all = np.concatenate([self.pkey, newk.key.to_numpy()])
            mass_all = np.concatenate([self.pmass, mass_new])
            fp_all = np.concatenate([self.pfp_packed, fp_new])
            o = np.argsort(mass_all, kind="stable")
            inv = np.empty_like(o)
            inv[o] = np.arange(len(o))
            self.pos = inv[self.pos]
            self.pkey, self.pmass, self.pfp_packed = key_all[o], mass_all[o], fp_all[o]
            k2p = pd.Series(np.arange(len(self.pkey)), index=self.pkey)
            # Zenodo の spectrum を store に足す (prep_peaks・入力メタは pp_pub と同じ規則)
            mz, it, lens = [], [], []
            for x in Z.itertuples():
                a, b = prep_peaks(x.ms2_mzs, x.ms2_normalized_intensities, float(x.precursor_mz))
                mz.append(a.astype(np.float32))
                it.append(b.astype(np.float32))
                lens.append(len(a))
            lens = np.array(lens)
            assert (lens > 0).all(), "peak 0 の spectrum"
            base_row = len(self.off) - 1
            self.mz = np.concatenate([self.mz] + mz)
            self.it = np.concatenate([self.it] + it)
            self.off = np.concatenate([self.off, self.off[-1] + np.cumsum(lens)])
            self.prec = np.concatenate([self.prec, Z.precursor_mz.to_numpy(np.float32)])
            ad_new = np.array([ADDUCT_IX[a] for a in Z.adduct], np.int64)
            self.ad = np.concatenate([self.ad, ad_new])
            self.ins = np.concatenate([self.ins, np.array([instr_family(s) for s in Z.instrument_type], np.int64)])
            self.ce = np.concatenate([self.ce, np.array([ce_value(v) for v in Z.collision_energy_ev], np.float32)])
            self.mode = np.concatenate([self.mode, np.where(Z.ionization_mode == "positive", 1.0, -1.0).astype(np.float32)])
            new_idx = np.arange(n0, n0 + len(Z))
            self.row = np.concatenate([self.row, base_row + np.arange(len(Z))])
            self.pos = np.concatenate([self.pos, k2p.reindex(Z.key).to_numpy().astype(np.int64)])
            self.gid = np.concatenate([self.gid, np.full(len(Z), -1)])
            self.is_val = np.concatenate([self.is_val, np.zeros(len(Z), bool)])
            self.is_pos = np.concatenate([self.is_pos, Z.adduct.isin(POSN).to_numpy()])
            order = np.argsort(self.pos, kind="stable")
            self.grp_order = order
            sp = self.pos[order]
            self.grp_lo = np.searchsorted(sp, self.pos, "left")
            self.grp_hi = np.searchsorted(sp, self.pos, "right")
            self.new_pos = new_idx[Z.set.isin(["S1", "S2pos"]).to_numpy()]
            self.tr = np.concatenate([self.tr, new_idx[(Z.set == "S2mh").to_numpy()]])   # S2 の MH は anchor へ
            self.stats.update(n_new=int(len(self.new_pos)), n_s2mh=int((Z.set == "S2mh").sum()), n_pool_added=int(len(newk)),
                              new_by_adduct=Z[Z.set != "S2mh"].adduct.value_counts().to_dict())
        else:
            self.new_pos = np.zeros(0, np.int64)
        self.s3 = self.tr[self.is_pos[self.tr]]
        assert len(self.s3) > 1000, f"S3 が少ない ({len(self.s3)})"
        print("DataFT:", self.stats, flush=True)

    def peers(self, i, rng, kmax=4):
        if not self.is_pos[i]:
            return super().peers(i, rng, kmax)
        lo, hi = self.grp_lo[i], self.grp_hi[i]
        cand = self.grp_order[lo:hi]
        cand = cand[(self.is_val[cand] == self.is_val[i]) & self.is_pos[cand]]
        if len(cand) <= 1:
            return [i]
        k = int(rng.integers(2, min(kmax, len(cand)) + 1))
        pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
        if i not in pick:
            pick = np.concatenate([[i], pick[:-1]])
        return list(pick)


def batches(D, a, seed):
    rng = np.random.default_rng(seed)
    f3, fn = FRAC[a.arm]
    n3, nn = int(round(a.bs * f3)), int(round(a.bs * fn))
    na = a.bs - n3 - nn
    while True:
        ids = np.concatenate([rng.choice(D.tr, na, replace=False), rng.choice(D.s3, n3, replace=False) if n3 else [],
                              rng.choice(D.new_pos, nn, replace=len(D.new_pos) < nn) if nn else []]).astype(np.int64)
        yield D.batch(ids, a.K, rng, aug=True, merge_p=a.merge_p)


def main():
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=["single", "merged"])
    ap.add_argument("--seed", type=int, required=True, choices=[7, 17], help="F100 の seed (初期値と val の group)")
    ap.add_argument("--arm", required=True, choices=list(FRAC))
    ap.add_argument("--data-seed", type=int, default=0, help="batch の順の seed (FT0′ だけ 1)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--K", type=int, default=63)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--loaders", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 4)) - 1)
    a = ap.parse_args()
    a.merge_p = 0.6 if a.view == "merged" else 0.0
    out = P050 / "ft"
    out.mkdir(parents=True, exist_ok=True)
    name = f"fp_{a.view}_{a.arm}{a.tag}_s{a.seed}"
    dev = "cuda"
    torch.manual_seed(1000 * a.data_seed + a.seed)
    D = DataFT(a.seed, a.arm)
    PFP = torch.from_numpy(np.unpackbits(D.pfp_packed, axis=1)[:, :N_BITS_PUB]).to(dev)
    del D.pfp_packed
    ck = torch.load(F100 / f"fp_{a.view}_all_s{a.seed}.pt", map_location="cpu")
    net = build_net(N_BITS_PUB, ck["d"], ck["layers"])
    net.load_state_dict(ck["model"], strict=True)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))

    def lr_at(s):
        if s < a.warm:
            return a.lr * s / max(1, a.warm)
        p = (s - a.warm) / max(1, a.steps - a.warm)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    class It(torch.utils.data.IterableDataset):
        def __iter__(self):
            w = torch.utils.data.get_worker_info()
            yield from batches(D, a, 1_000_000 * (a.data_seed + 1) + 1000 * a.seed + 50 + (w.id if w else 0))

    dl = iter(torch.utils.data.DataLoader(It(), batch_size=None, num_workers=max(a.loaders, 1), prefetch_factor=4, persistent_workers=True))
    # val: F100 の p008_fpnet と同じ 2,048 抽出 (rng(seed+1))。posnon (timsTOF)・負イオンの部分集合も記録
    vrng = np.random.default_rng(a.seed + 1)
    vids = vrng.choice(D.va, size=min(2048, len(D.va)), replace=False)
    vbatches = [D.batch(vids[s:s + 128], a.K, np.random.default_rng(s), aug=False, merge_p=a.merge_p) for s in range(0, len(vids), 128)]
    vsub = {"pos_tims": D.is_pos[vids], "neg": D.mode[D.row[vids]] < 0}

    def T(x, dt=None):
        t = torch.as_tensor(np.asarray(x), device=dev)
        return t if dt is None else t.to(dt)

    def scores(z, cand):
        FPc = PFP[T(cand) if not torch.is_tensor(cand) else cand].float()
        raw = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)
        return (raw - raw.mean(1, keepdim=True)) / math.sqrt(N_BITS_PUB)

    def fwd(inp):
        mz, it, pad, prec, ad, ins, ce, mode = inp
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(T(mz), T(it), T(pad), T(prec, torch.float32), T(ad, torch.long), T(ins, torch.long), T(ce, torch.float32),
                    T(mode, torch.float32))
        return z.float()

    def val(step):
        net.eval()
        hit, bces = [], []
        with torch.no_grad():
            for vin, vpos, vcand in vbatches:
                vz = fwd(vin)
                bces.append(F.binary_cross_entropy_with_logits(vz, PFP[T(vpos)].float()).item())
                hit.append((scores(vz, vcand).argmax(1) == 0).cpu().numpy())
        net.train()
        h = np.concatenate(hit)
        r = {"step": step, "val_hardneg_top1": float(h.mean()), "val_bce": float(np.mean(bces)), "sec": round(time.time() - t0)}
        for k, m in vsub.items():
            r[f"top1_{k}"] = float(h[m].mean()) if m.any() else None
            r[f"n_{k}"] = int(m.sum())
        print(f"  VAL step {step} {r}", flush=True)
        return r

    t0 = time.time()
    hist = [val(0)]
    run = {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        inp, pos, cand = next(dl)
        z = fwd(inp)
        lb = F.binary_cross_entropy_with_logits(z, PFP[T(pos)].float())
        sc = scores(z, T(cand, torch.long))
        lc = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=dev))
        loss = lb + a.lam * lc
        assert torch.isfinite(loss), f"step {step}: 非有限の loss"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run["b"] += lb.item()
        run["c"] += lc.item()
        run["acc"] += (sc.argmax(1) == 0).float().mean().item()
        run["n"] += 1
        if step % 500 == 0:
            el = time.time() - t0
            n = max(run["n"], 1)
            print(f"step {step} bce {run['b'] / n:.4f} ctr {run['c'] / n:.4f} top1 {run['acc'] / n:.3f} lr {lr_at(step):.2e} "
                  f"{el:.0f}s {(step + 1) * a.bs / max(el, 1):.0f} spec/s", flush=True)
            run = {"b": 0.0, "c": 0.0, "acc": 0.0, "n": 0}
        if (step + 1) % a.val_every == 0:
            hist.append(val(step + 1))
            forget = {h["step"]: h["val_hardneg_top1"] < hist[0]["val_hardneg_top1"] - 0.03 for h in hist if h["step"] in (6000, a.steps)}
            json.dump({"name": name, "args": vars(a), "data": D.stats, "hist": hist, "forgetting": forget},
                      open(out / f"{name}.json", "w"), indent=1, default=str)
    torch.save({"model": net.state_dict(), "step": a.steps, "nbits": N_BITS_PUB, "d": ck["d"], "layers": ck["layers"]}, out / f"{name}.pt")
    print(f"DONE {name} val top1 {hist[0]['val_hardneg_top1']:.4f} → {hist[-1]['val_hardneg_top1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
