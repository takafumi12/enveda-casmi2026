"""Train the spectrum->fingerprint transformer.

python scripts/06_train_fpnet.py --steps 40000 --out work/fpnet_a.pt
"""
import os, sys, time, math, argparse, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from casmi import fpnet, chem
from casmi.traindata import Data, window_mrr, ELEMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=40000); ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--layers', type=int, default=8); ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--K', type=int, default=63); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--mu', type=float, default=0.1)
    ap.add_argument('--warm', type=int, default=2000); ap.add_argument('--merge_p', type=float, default=0.5)
    ap.add_argument('--out', default='work/fpnet_a.pt'); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--val_every', type=int, default=2000); ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--resume', default='')
    ap.add_argument('--holdout', default='np,nplib,syn,plusk,twin')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(a.seed)
    print('args', vars(a), flush=True)   # p136: seed の記録
    D = Data(dev, K=a.K, seed=a.seed, holdout_folds=tuple(a.holdout.split(',')))
    model = fpnet.FPNet(D.nbits, d=a.d, layers=a.layers, heads=a.heads).to(dev)
    print('params %.1fM' % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))
    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck.get('ema', ck['model']))
        if 'opt' in ck: opt.load_state_dict(ck['opt'])
        start = ck['step']; print('resumed at', start, flush=True)

    def lr_at(s):
        if s < a.warm:
            return a.lr * s / max(1, a.warm)
        p = (s - a.warm) / max(1, a.steps - a.warm)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    # fixed validation sets
    rng = np.random.default_rng(123)
    np_ids = np.where((D.fold[D.sid] == 'np') & (D.lib == 9))[0]
    nplib_ids = np.where(D.fold[D.sid] == 'nplib')[0]; nplib_ids = rng.choice(nplib_ids, min(2000, len(nplib_ids)), replace=False)
    syn_ids = np.where(D.fold[D.sid] == 'syn')[0]; syn_ids = rng.choice(syn_ids, min(1500, len(syn_ids)), replace=False)
    if os.environ.get('P136_VAL_NPZ'):   # p136: 測る版 R_m の検証の組 (練習問題の構造ごと外した側の行、prep が EV1・FC1 と交わらないことを assert 済み)
        vz = np.load(os.environ['P136_VAL_NPZ']); np_ids, nplib_ids, syn_ids = vz['np_ids'], vz['nplib_ids'], vz['syn_ids']
    print(f'val sets: np {len(np_ids)} nplib {len(nplib_ids)} syn {len(syn_ids)}', flush=True)

    t0 = time.time(); acc = dict(bce=0.0, ctr=0.0, top1=0.0, el=0.0, n=0)
    best = -1.0
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        ids = D.sample_ids(a.bs)
        inp, pos, cand = D.batch(ids, a.merge_p, True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, el = model(*inp)
        z = z.float(); el = el.float()
        ypos = fpnet.unpack_gpu(D.PFP[pos], D.nbits)
        lb = F.binary_cross_entropy_with_logits(z, ypos)
        FPc = fpnet.unpack_gpu(D.PFP[cand], D.nbits)                 # (B,K+1,nbits)
        raw = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)
        sc = (raw - raw.mean(1, keepdim=True)) / math.sqrt(D.nbits)
        tgt = torch.zeros(len(ids), dtype=torch.long, device=dev)
        lc = F.cross_entropy(sc, tgt)
        le = F.mse_loss(el, D.elem[pos])
        loss = lb + a.lam * lc + a.mu * le
        if not torch.isfinite(loss):
            print('non-finite loss, skip', flush=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            dec = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        acc['bce'] += lb.item(); acc['ctr'] += lc.item(); acc['el'] += le.item()
        acc['top1'] += (sc.argmax(1) == 0).float().mean().item(); acc['n'] += 1
        if step % 200 == 0:
            n = max(acc['n'], 1); el_t = time.time() - t0
            print(f"step {step} bce {acc['bce']/n:.4f} ctr {acc['ctr']/n:.4f} top1 {acc['top1']/n:.3f} el {acc['el']/n:.3f} "
                  f"lr {lr_at(step):.2e} {el_t:.0f}s {(step-start+1)*a.bs/max(el_t,1):.0f} spec/s", flush=True)
            acc = dict(bce=0.0, ctr=0.0, top1=0.0, el=0.0, n=0)
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            m_np, _ = window_mrr(ema, D, np_ids, dev)
            m_npm, _ = window_mrr(ema, D, np_ids, dev, merged=True)
            m_nl, _ = window_mrr(ema, D, nplib_ids, dev)
            m_sy, _ = window_mrr(ema, D, syn_ids, dev)
            score = 0.5 * m_np + 0.5 * m_npm
            tag = ' <- best' if score > best else ''
            print(f'  VAL step {step+1}: np {m_np:.4f} np-merged {m_npm:.4f} nplib {m_nl:.4f} syn {m_sy:.4f}{tag}', flush=True)
            if score > best:
                best = score
                fpnet.save_ckpt(a.out, ema, step + 1, extra=dict(val=dict(np=m_np, npm=m_npm, nplib=m_nl, syn=m_sy)))
            fpnet.save_ckpt(a.out.replace('.pt', '_last.pt'), model, step + 1,
                            extra=dict(ema=ema.state_dict(), opt=opt.state_dict()))
    if os.environ.get('P136_SAVE_LAST_EMA'):   # p136: R_m は最後の step の EMA を使う (検証の値で選ばない、設計レビュー B1)
        fpnet.save_ckpt(a.out.replace('.pt', '_lastema.pt'), ema, a.steps, extra=dict(seed=a.seed, K=a.K, holdout=a.holdout))
    print('done; best', best, flush=True)


if __name__ == '__main__':
    main()
