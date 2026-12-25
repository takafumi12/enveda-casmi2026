"""Train the cross-encoder reranker on top of a frozen FPNet.

python scripts/06b_train_xenc.py --fpnet work/fpnet_a.pt --steps 20000 --out work/xenc_a.pt
"""
import os, sys, time, math, argparse, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from casmi import fpnet, xenc, graphs
from casmi.traindata import Data
from casmi.spectra import merge_spectra


def graph_items(G, pids):
    out = []
    for p in pids:
        g = G.get(int(p))
        if g is None:
            g = (np.zeros((0, graphs.N_ATOM_FEAT), np.uint8), np.zeros((0, 0), np.uint8), np.zeros((0, 0), np.uint8))
        out.append(g)
    return out


@torch.no_grad()
def eval_window(model, fp, D, G, spec_ids, device, merged=False, max_cand=400):
    """Window MRR@25 with the cross-encoder score (and fz-only for reference)."""
    model.eval()
    rr, rr_fz = [], []
    if merged:
        groups = {}
        for i in spec_ids:
            groups.setdefault((D.sid[i], D.mode[i]), []).append(i)
        entries = list(groups.values())
    else:
        entries = [[i] for i in spec_ids]
    for idxs in entries:
        i = idxs[0]
        if len(idxs) == 1:
            mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]; ce = D.ce[i]; nm = max(1, D.ce_n[i])
        else:
            mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
            ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
            nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
        pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
        item = dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]), ce=0.0 if np.isnan(ce) else float(ce),
                    ce_known=0.0 if np.isnan(ce) else 1.0, n_merged=min(nm, 8), mode=float(D.mode[i]))
        pid = D.sid2pid[D.sid[i]]
        m = D.pmass[pid]; tol = m * 10e-6
        lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
        cand = np.arange(lo, hi)
        if len(cand) > max_cand:
            cand = np.concatenate([[pid], np.random.default_rng(0).choice(cand[cand != pid], max_cand - 1, replace=False)])
        args = fpnet.collate([item], device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            sx, spad = fp.encode(*args); z = fp(*args)[0].float()
        FPc = fpnet.unpack_gpu(D.PFP[torch.as_tensor(cand, device=device)], D.nbits)
        fz = FPc @ z[0]
        fzs = (fz - fz.mean()) / (fz.std() + 1e-6)
        scores = torch.zeros(len(cand), device=device)
        gi = graph_items(G, cand)
        for s in range(0, len(cand), 128):
            atoms, spd, bond, apad = xenc.collate_graphs(gi[s:s + 128], device)
            n = atoms.shape[0]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                scores[s:s + n] = model(sx.expand(n, -1, -1), spad.expand(n, -1), atoms, spd, bond, apad, fzs[s:s + n]).float()
        t = int(np.where(cand == pid)[0][0])
        rank = int((scores > scores[t]).sum().item()) + 1; rr.append(1.0 / rank if rank <= 25 else 0.0)
        rank = int((fz > fz[t]).sum().item()) + 1; rr_fz.append(1.0 / rank if rank <= 25 else 0.0)
    model.train()
    return float(np.mean(rr)), float(np.mean(rr_fz))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fpnet', default='work/fpnet_a.pt'); ap.add_argument('--out', default='work/xenc_a.pt')
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--bs', type=int, default=24)
    ap.add_argument('--K', type=int, default=15); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--d', type=int, default=256); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--warm', type=int, default=1000); ap.add_argument('--merge_p', type=float, default=0.5)
    ap.add_argument('--val_every', type=int, default=1000); ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--ema', type=float, default=0.998)
    a = ap.parse_args()
    dev = 'cuda'; torch.manual_seed(a.seed)
    D = Data(dev, K=a.K, seed=a.seed)
    G = graphs.GraphStore('work/pool_graph')
    fp = fpnet.load_model(a.fpnet, dev)
    for p in fp.parameters():
        p.requires_grad_(False)
    model = xenc.XEnc(d_spec=fp.d, d=a.d, layers=a.layers).to(dev)
    print('xenc params %.1fM' % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))

    def lr_at(s):
        if s < a.warm:
            return a.lr * s / max(1, a.warm)
        p = (s - a.warm) / max(1, a.steps - a.warm)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    rng = np.random.default_rng(123)
    np_ids = np.where((D.fold[D.sid] == 'np') & (D.lib == 9))[0]
    nplib_ids = np.where(D.fold[D.sid] == 'nplib')[0]; nplib_ids = rng.choice(nplib_ids, 600, replace=False)
    t0 = time.time(); acc = dict(loss=0.0, top1=0.0, top1_fz=0.0, n=0); best = -1.0
    K1 = a.K + 1
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        ids = D.sample_ids(a.bs)
        inp, pos, cand = D.batch(ids, a.merge_p, True)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            sx, spad = fp.encode(*inp); z = fp(*inp)[0].float()
        FPc = fpnet.unpack_gpu(D.PFP[cand], D.nbits)                       # (B,K1,nbits)
        fz = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)                   # (B,K1)
        fzs = (fz - fz.mean(1, keepdim=True)) / (fz.std(1, keepdim=True) + 1e-6)
        cflat = cand.reshape(-1).cpu().numpy()
        atoms, spd, bond, apad = xenc.collate_graphs(graph_items(G, cflat), dev)
        B = len(ids)
        sxe = sx.repeat_interleave(K1, 0); spe = spad.repeat_interleave(K1, 0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            sc = model(sxe, spe, atoms, spd, bond, apad, fzs.reshape(-1)).float().view(B, K1)
        tgt = torch.zeros(B, dtype=torch.long, device=dev)
        loss = F.cross_entropy(sc, tgt)
        if not torch.isfinite(loss):
            print('non-finite loss, skip', flush=True); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            dec = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        acc['loss'] += loss.item(); acc['top1'] += (sc.argmax(1) == 0).float().mean().item()
        acc['top1_fz'] += (fz.argmax(1) == 0).float().mean().item(); acc['n'] += 1
        if step % 100 == 0:
            n = max(acc['n'], 1); el = time.time() - t0
            print(f"step {step} loss {acc['loss']/n:.4f} top1 {acc['top1']/n:.3f} (fz {acc['top1_fz']/n:.3f}) lr {lr_at(step):.2e} {el:.0f}s", flush=True)
            acc = dict(loss=0.0, top1=0.0, top1_fz=0.0, n=0)
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            m_np, f_np = eval_window(ema, fp, D, G, np_ids, dev)
            m_npm, f_npm = eval_window(ema, fp, D, G, np_ids, dev, merged=True)
            m_nl, f_nl = eval_window(ema, fp, D, G, nplib_ids, dev)
            score = 0.5 * (m_np + m_npm)
            tag = ' <- best' if score > best else ''
            print(f'  VAL step {step+1}: np {m_np:.4f} (fz {f_np:.4f}) np-merged {m_npm:.4f} (fz {f_npm:.4f}) nplib {m_nl:.4f} (fz {f_nl:.4f}){tag}', flush=True)
            if score > best:
                best = score
                xenc.save_ckpt(a.out, ema, step + 1, extra=dict(val=dict(np=m_np, npm=m_npm, nplib=m_nl), fpnet=a.fpnet))
    print('done; best', best)


if __name__ == '__main__':
    main()
