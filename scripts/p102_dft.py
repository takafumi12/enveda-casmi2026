#!/usr/bin/env python3
"""PROP-102 段 2: 自前の D — DreaMS の ssl ckpt (host 可、MIT/CC-BY) を J ∪ H 抜きの train で fine-tune する (.venv_fwd = torch 2.6・numba・engine と同じ rdkit 2025.3.6、GPU 1 枚)。

fe_D (Ahmed v4b の fe_D.pt) の ckpt に残る args を手本にする: DreamsFP (Ahmed の MIT の port、casmi/dreams_model.py)・
10,226 bit (v2-pool の fp_bits = fe_D と同じ bit の空間)・n_peaks 60・cond_target prec・bs 128・20k step・lr backbone 3e-5 /
head 3e-4・wd 0.01 / 0.05・warm 1000 → cosine (下限 5%)・K 63・lam 1.0 (f·z の CE)・mu 0.1 (元素の頭)・merge_p 0.5・EMA 0.999・
grad ckpt・attn bf16。fe_D の学習 script は公開されていないので、損失は自前の FPNet (scripts/p008_fpnet.py、Q の recipe) と同じ型:
BCE + lam·CE(正解 + ±10 ppm 窓の 63 decoy、f·z を例内で中心化して /√nbits) + mu·MSE(元素の頭, log1p 個数)。
学習データは Ahmed の casmi.traindata.Data (MIT) を、`scripts/p102_dft_prep.py` の work dir (全 train の library、J ∪ H の構造を
'hold' で除く) で読む。decoy の pool からも J ∪ H の key を除く (pool_excl.npy、Q と同じ)。

val (2,000 step ごと、EMA の重み): (a) train の 2% の構造 (学習から除く) の single の val BCE・hard-neg top1 (b) MB116 の view 単独の
正解の窓の MRR@25 (v2-pool の ±10 ppm 窓、z = 0.5·(single の平均 + merged の平均) = ctxlib.fz_model('avg')、順位 = 1 + 上の数)。
学習前に fe_D を同じ計器で測り、段 2 の中止の線 (p102-rule stage1_2_abort) を同じ計器の対で当てる:
  val の損失 (BCE + lam·CE) が下がらない (最後 ≥ 2,000 step)。BCE 単独は CE の項で logit の尺度が育つと上がりうる (fe_D も 0.35) ので使わない または MB116 の窓の MRR が fe_D − 0.05 未満 → noD で段 3 へ
出力: data/processed/p102/dft/<name>/{dft_ema.pt, dft_last.pt, hist.json}
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_dft.py --name own_d_s11
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
V4B = os.path.join(MAIN, 'external/pub420/ds/casmi26-v4b-models')
DFT = os.path.join(MAIN, 'processed/p102/dft')
SSL = os.path.join(MAIN, 'external/dreams/hf/ssl_model.ckpt')
MB = os.path.join(MAIN, 'processed/p033/panels/mb116')
sys.path.insert(0, os.path.join(V4B, 'code'))  # Ahmed の casmi (MIT)。本 repo の src/casmi は入れない (名前が衝突する)

from casmi import chem, fpnet, fpnet6, traindata  # noqa: E402
from casmi import dreams_model as dm  # noqa: E402
from casmi.spectra import clean_peaks, merge_spectra  # noqa: E402

BCFG = dict(graphormer='key', pad_mode='faithful', fourier_fp32=True, fourier_chunk=4096, fourier_ckpt=True, attn_fp32=False)


class Data(traindata.Data):
    """decoy の pool から J ∪ H の key を除き、train の 2% の構造を val に分ける。"""

    def setup(self, pex, val_frac, seed):
        self.allowed = np.flatnonzero(~pex)
        self.amass = self.pmass[self.allowed]
        rng = np.random.default_rng(seed)
        us = np.unique(self.sid[self.tr])
        vs = rng.choice(us, max(1, int(len(us) * val_frac)), replace=False)
        isv = np.isin(self.sid[self.tr], vs)
        self.va = self.tr[isv]; self.tr = self.tr[~isv]
        key = self.sid * 2 + (self.mode > 0)
        self.tr_groups = np.array([self.key2g[k] for k in np.unique(key[self.tr])])

    def negatives(self, pos):
        m = self.pmass[pos]; tol = m * self.ppm * 1e-6
        lo = np.searchsorted(self.amass, m - tol, 'left'); hi = np.searchsorted(self.amass, m + tol, 'right')
        A = len(self.allowed)
        out = np.empty((len(pos), self.K), np.int64)
        for r in range(len(pos)):
            n = hi[r] - lo[r]
            c = self.rng.integers(lo[r], hi[r], self.K) if n > 1 else self.rng.integers(0, A, self.K)
            if 1 < n < 8:
                k = self.K // 2
                c[k:] = self.rng.integers(0, A, self.K - k)
            c = self.allowed[c]
            bad = c == pos[r]
            c[bad] = self.allowed[(np.searchsorted(self.allowed, pos[r]) + 1) % A]
            out[r] = c
        return out

    def np_batch(self, ids, merge_p, aug):
        items = [self.item(int(i), merge_p, aug) for i in ids]
        inp = fpnet.collate(items, 'cpu')
        pos = self.sid2pid[self.sid[ids]]
        cand = np.concatenate([pos[:, None], self.negatives(pos)], 1)
        return inp, torch.as_tensor(pos), torch.as_tensor(cand)


def mb116_items():
    """MB116 の分子ごとの (single items, merged items, 正解の pool の行)。v1engine.v6_items と同じ組み立て (prepare = clean_peaks)。"""
    t = pd.read_parquet(os.path.join(MB, 'test.parquet'))
    tr = pd.read_parquet(os.path.join(MB, 'truth.parquet')).set_index('molecule_id')['key']
    pool = pd.read_parquet(os.path.join(DFT, 'work/pool_meta.parquet'), columns=['key'])
    k2p = dict(zip(pool['key'].to_numpy(), np.arange(len(pool))))
    out = []
    for mid, g in t.groupby('molecule_id', sort=True):
        sp = []
        for r in g.head(16).itertuples():
            prec = float(r.precursor_mz)
            m, v = clean_peaks(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64), prec, 0.001, 512, 2.0)
            ce = np.asarray(r.collision_energy_ev, np.float64) if r.collision_energy_ev is not None else np.zeros(0)
            ce = ce[np.isfinite(ce)]
            sp.append(dict(mz=m, it=v, prec=prec, adduct=r.adduct, ce=float(ce.mean()) if len(ce) else None,
                           ce_n=max(1, len(ce)), mode=1 if r.ionization_mode == 'positive' else -1))
        its = []
        for s in sp:
            pm, pi = fpnet6.prep_peaks(s['mz'], s['it'], s['prec'])
            its.append(dict(mz=pm, it=pi, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']), ce=s['ce'] or 0.0,
                            ce_known=1.0 if s['ce'] is not None else 0.0, n_merged=min(s['ce_n'], 8), mode=float(s['mode'])))
        itm = []
        for md in (1, -1):
            grp = [s for s in sp if s['mode'] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pm, pi = fpnet6.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] is not None]
            ads = pd.Series([s['adduct'] for s in grp]).value_counts()
            ad = sorted(ads[ads == ads.max()].index)[0]
            itm.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad), ce=float(np.mean(ces)) if ces else 0.0,
                            ce_known=1.0 if ces else 0.0, n_merged=min(sum(s['ce_n'] for s in grp), 8), mode=float(md)))
        out.append((mid, its, itm, k2p[tr[mid]]))
    assert len(out) == 116, len(out)
    return out


@torch.no_grad()
def mb116_mrr(model, MBI, D, dev):
    model.eval()
    rr = []
    for mid, its, itm, pid in MBI:
        zs = [model(*fpnet.collate(x, dev))[0].float().mean(0) for x in (its, itm) if x]
        z = 0.5 * (zs[0] + zs[1]) if len(zs) == 2 else zs[0]
        m = D.pmass[pid]; tol = m * 10e-6
        lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
        fp = fpnet.unpack_gpu(D.PFPg[lo:hi], D.nbits)
        sc = fp @ z
        rank = int((sc > sc[pid - lo]).sum().item()) + 1
        rr.append(1.0 / rank if rank <= 25 else 0.0)
    return float(np.mean(rr))


@torch.no_grad()
def val_metrics(model, VB, D, dev):
    model.eval()
    b, a, c = [], [], []
    for inp, pos, cand in VB:
        inp = tuple(x.to(dev) for x in inp)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(*inp)[0].float()
        y = fpnet.unpack_gpu(D.PFPg[pos.to(dev)], D.nbits)
        b.append(F.binary_cross_entropy_with_logits(z, y).item())
        sc = score(z, cand.to(dev), D)
        a.append((sc.argmax(1) == 0).float().mean().item())
        c.append(F.cross_entropy(sc, torch.zeros(len(sc), dtype=torch.long, device=dev)).item())
    return float(np.mean(b)), float(np.mean(a)), float(np.mean(c))


def score(z, cand, D):
    fp = fpnet.unpack_gpu(D.PFPg[cand], D.nbits)
    raw = torch.bmm(fp, z.unsqueeze(-1)).squeeze(-1)
    return (raw - raw.mean(1, keepdim=True)) / math.sqrt(D.nbits)


def main():
    global DFT
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--n-peaks', type=int, default=60)
    ap.add_argument('--lr-backbone', type=float, default=3e-5)
    ap.add_argument('--lr-head', type=float, default=3e-4)
    ap.add_argument('--wd-backbone', type=float, default=0.01)
    ap.add_argument('--wd-head', type=float, default=0.05)
    ap.add_argument('--warm', type=int, default=1000)
    ap.add_argument('--lr-end', type=float, default=0.05)
    ap.add_argument('--K', type=int, default=63)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--mu', type=float, default=0.1)
    ap.add_argument('--merge-p', type=float, default=0.5)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--val-every', type=int, default=2000)
    ap.add_argument('--val-frac', type=float, default=0.02)
    ap.add_argument('--n-val', type=int, default=2048)
    ap.add_argument('--loaders', type=int, default=max(int(os.environ.get('CASMI_MAX_WORKERS', 8)) - 2, 1))
    ap.add_argument('--max-minutes', type=float, default=900)
    ap.add_argument('--dft-dir', default=DFT, help='PROP-102 段 4: work/・pool_excl.npy の置き場 (提出版 = processed/p102/dft_full)')
    a = ap.parse_args()
    DFT = os.path.realpath(a.dft_dir)
    out = os.path.join(DFT, a.name); os.makedirs(out, exist_ok=True)
    os.chdir(DFT)  # traindata は 'work/...' を相対で読む
    torch.manual_seed(a.seed)
    D = Data('cpu', K=a.K, seed=a.seed, holdout_folds=('hold',))
    pex = np.load(os.path.join(DFT, 'pool_excl.npy'))
    full = os.path.basename(DFT).startswith('dft_full')  # 提出版 (段 4、PROP-103 段 3 の dft_full_v1 も): 除く構造なし
    assert len(pex) == len(D.pmass) and (pex.sum() == 0 if full else 0 < pex.sum() < 20000), pex.sum()
    rxp = os.path.join(DFT, 'row_excl.npy')
    if os.path.exists(rxp):  # PROP-134 up1: 行の単位の除外 (roles_v1 の spectra.excl、p102_dft_prep.py --roles が書く)
        rx = np.load(rxp)
        assert len(rx) == len(D.sid), (len(rx), len(D.sid))
        n0 = len(D.tr); D.tr = D.tr[~rx[D.tr]]
        print(f'[dft] 行の除外 {n0 - len(D.tr):,} 本', flush=True)
        import importlib.util as _iu  # Ahmed の casmi と名前が衝突するので本 repo の casmi.roles は file から読む
        _sp = _iu.spec_from_file_location('p134_roles', os.path.join(ROOT, 'src/casmi/roles.py')); R = _iu.module_from_spec(_sp); _sp.loader.exec_module(R)
        wtr = np.load(os.path.join(DFT, 'work_train_row.npy'))
        pk = pd.read_parquet('work/pool_meta.parquet', columns=['key'])['key'].to_numpy()
        R.assert_upstream_sealed(rows=wtr[D.tr], keys=set(pk[~pex]), where='p102_dft')
    D.setup(pex, a.val_frac, a.seed)
    assert D.nbits == 10226, D.nbits
    hold_sid = set(pd.read_parquet('work/split.parquet').query("fold == 'hold'")['sid'])
    assert not (set(np.unique(D.sid[D.tr])) & hold_sid), 'hold の構造が学習に入る'
    print(f'[dft] train spectra {len(D.tr):,} / val spectra {len(D.va):,} / decoy pool {len(D.allowed):,}', flush=True)
    vr = np.random.default_rng(a.seed + 1)
    vids = vr.choice(D.va, size=min(a.n_val, len(D.va)), replace=False)
    D.rng = np.random.default_rng(12345)
    VB = [D.np_batch(vids[s:s + 128], 0.0, False) for s in range(0, len(vids), 128)]
    MBI = mb116_items()

    class It(torch.utils.data.IterableDataset):
        def __iter__(self):
            w = torch.utils.data.get_worker_info()
            D.rng = np.random.default_rng([a.seed, w.id if w else 0])
            while True:
                yield D.np_batch(D.sample_ids(a.bs), a.merge_p, True)

    dl = iter(torch.utils.data.DataLoader(It(), batch_size=None, num_workers=a.loaders, prefetch_factor=4, persistent_workers=True))
    dev = 'cuda'
    D.PFPg = D.PFP.to(dev); D.elemg = D.elem.to(dev)
    # 参照: fe_D (Ahmed) を同じ計器で
    feD = dm.load_dreams_fp(os.path.join(V4B, 'fe_D.pt'), dev)
    ref = dict(mb116_mrr=mb116_mrr(feD, MBI, D, dev))
    ref['val_bce'], ref['val_top1'], ref['val_ce'] = val_metrics(feD, VB, D, dev)
    del feD; torch.cuda.empty_cache()
    print(f'[dft] fe_D 参照: {ref}', flush=True)

    model, rep = dm.build_dreams_fp(10226, SSL, n_peaks=a.n_peaks, neg_shift=True, cond_target='prec', verbose=False, **BCFG)
    model = model.to(dev); model.backbone.set_grad_checkpointing(True); model.train()
    groups = model.param_groups()
    pg = []
    for g, ps in groups.items():
        new = g == 'new'
        pg.append(dict(params=[p for _, p in ps], lr0=a.lr_head if new else a.lr_backbone, weight_decay=a.wd_head if new else a.wd_backbone))
    opt = torch.optim.AdamW(pg, lr=a.lr_backbone, betas=(0.9, 0.98))
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    mp = [p for p in model.parameters()]; ep = [p for p in ema.parameters()]

    def lr_mult(s):
        if s < a.warm:
            return s / max(1, a.warm)
        p = min((s - a.warm) / max(1, a.steps - a.warm), 1.0)
        return a.lr_end + (1 - a.lr_end) * 0.5 * (1 + math.cos(math.pi * p))

    hist = []
    vb0, vt0, vc0 = val_metrics(model, VB, D, dev); model.train()
    hist.append(dict(step=0, val_bce=vb0, val_top1=vt0, val_ce=vc0, val_loss=vb0 + a.lam * vc0))
    print(f'[dft] step 0 (ssl + 0 初期化の頭) val_bce {vb0:.4f} top1 {vt0:.3f}', flush=True)
    t0 = time.time(); run = dict(b=0.0, c=0.0, e=0.0, acc=0.0, n=0)
    step = 0
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = g['lr0'] * lr_mult(step)
        inp, pos, cand = next(dl)
        inp = tuple(x.to(dev, non_blocking=True) for x in inp); pos = pos.to(dev); cand = cand.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, el = model(*inp)
        z = z.float(); el = el.float()
        y = fpnet.unpack_gpu(D.PFPg[pos], D.nbits)
        lb = F.binary_cross_entropy_with_logits(z, y)
        sc = score(z, cand, D)
        lc = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=dev))
        le = F.mse_loss(el, D.elemg[pos])
        loss = lb + a.lam * lc + a.mu * le
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            print(f'  step {step}: 非有限の loss、skip', flush=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ep, a.ema); torch._foreach_add_(ep, mp, alpha=1 - a.ema)
        run['b'] += lb.item(); run['c'] += lc.item(); run['e'] += le.item(); run['acc'] += (sc.argmax(1) == 0).float().mean().item(); run['n'] += 1
        if step % 200 == 0:
            n = max(run['n'], 1); el_t = time.time() - t0
            print(f"step {step} bce {run['b'] / n:.4f} ctr {run['c'] / n:.4f} elem {run['e'] / n:.4f} top1 {run['acc'] / n:.3f} "
                  f"lrm {lr_mult(step):.3f} {el_t:.0f}s {(step + 1) / max(el_t, 1):.2f} step/s", flush=True)
            run = dict(b=0.0, c=0.0, e=0.0, acc=0.0, n=0)
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            vb, vt, vc = val_metrics(ema, VB, D, dev)
            mm = mb116_mrr(ema, MBI, D, dev)
            hist.append(dict(step=step + 1, val_bce=vb, val_top1=vt, val_ce=vc, val_loss=vb + a.lam * vc, mb116_mrr=mm, sec=round(time.time() - t0)))
            print(f'  VAL(EMA) step {step + 1} val_bce {vb:.4f} ce {vc:.4f} top1 {vt:.3f} mb116_mrr {mm:.4f} (fe_D {ref["mb116_mrr"]:.4f})', flush=True)
            json.dump(dict(args=vars(a), ref_feD=ref, hist=hist, n_train=int(len(D.tr)), n_val=int(len(D.va))),
                      open(os.path.join(out, 'hist.json'), 'w'), indent=1)
            model.train()
        if (time.time() - t0) / 60 > a.max_minutes:
            print('時間上限 → 打ち切り', flush=True); break
    # EMA の buffer (SinEmb の inv 等の定数) は学習で変わらないので copy のままでよい
    note = f'PROP-102 自前の D: DreaMS ssl ckpt を J ∪ H 抜きで fine-tune、EMA {a.ema} の重み step {step + 1}'
    dm.save_dreams_fp(os.path.join(out, 'dft_ema.pt'), ema, step + 1, extra=dict(args=vars(a), val=hist[-1], note=note))
    dm.save_dreams_fp(os.path.join(out, 'dft_last.pt'), model, step + 1, extra=dict(args=vars(a), val=None, note=note + ' (EMA でない)'))
    # 中止の線 (p102-rule stage1_2_abort、同じ計器の対)
    h2k = next(h for h in hist if h['step'] >= min(2000, a.steps))
    last = hist[-1]
    loss_down = last['val_loss'] < h2k['val_loss'] or last is h2k  # 損失 = 学習の目的の BCE + lam·CE (元素の頭を除く)
    mb_ok = last['mb116_mrr'] >= ref['mb116_mrr'] - 0.05
    verdict = dict(loss_down=bool(loss_down), mb116_ok=bool(mb_ok), abort=bool(not (loss_down and mb_ok)),
                   mb116_own=last['mb116_mrr'], mb116_feD=ref['mb116_mrr'], val_loss_2k=h2k['val_loss'], val_loss_last=last['val_loss'])
    json.dump(dict(args=vars(a), ref_feD=ref, hist=hist, verdict=verdict, n_train=int(len(D.tr)), n_val=int(len(D.va))),
              open(os.path.join(out, 'hist.json'), 'w'), indent=1)
    print(f'[dft] DONE {json.dumps(verdict)}', flush=True)


if __name__ == '__main__':
    main()
