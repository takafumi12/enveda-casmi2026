import os, sys
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)
sys.path.insert(0, 'work/analysis/dreams_ft'); sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
torch.set_num_threads(4)
import dreams_model as dm
exec(open('work/analysis/dreams_ft/ssl_check.py', encoding='utf-8').read().split("res = dict(load=")[0].split("model = dm.DreaMSBackbone")[0])
model = dm.DreaMSBackbone(dm.BackboneCfg(ssl_heads=True)); dm.load_ssl_state(model, 'data/external/dreams/ssl_model.ckpt'); model.to('cuda').eval()
g = np.random.default_rng(7)
ids = g.choice(np.where(base & (meta['mode'].values == 1))[0], 3000, replace=False)
npk = np.minimum(meta.n_clean.values[ids], 60)
def masked(ids, n_peaks, seed):
    gg = np.random.default_rng(seed)
    S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i+1]], IT[off[i]:off[i+1]], meta.precursor_mz.values[i], n_peaks) for i in ids])
    rows, toks, true = [], [], []
    for r in range(len(S)):
        c = np.where((S[r,:,1]>0)&(S[r,:,1]<1))[0]; k = max(2, int(round(len(c)*0.3)))
        m = gg.choice(c, k, replace=False, p=S[r,c,1]/S[r,c,1].sum()) if len(c) > k else c
        rows += [r]*len(m); toks += list(m); true += list(S[r,m,0]); S[r,m,0] = -1
    return torch.from_numpy(S), np.array(rows), np.array(toks), np.array(true)
@torch.no_grad()
def run(pad_mode, n_peaks, seed=0):
    model.cfg.pad_mode = pad_mode
    S, rows, toks, true = masked(ids, n_peaks, seed)
    hit = np.zeros(len(rows)); ce = np.zeros(len(rows))
    for s in range(0, len(S), 300):
        o = model(S[s:s+300].to('cuda'))
        sel = (rows>=s)&(rows<s+300)
        L = model.ssl_logits(o[torch.as_tensor(rows[sel]-s,device='cuda'), torch.as_tensor(toks[sel],device='cuda')]).float()
        t = torch.as_tensor(np.minimum(np.round(true[sel]/0.05).astype(np.int64),19999), device='cuda')
        hit[sel] = (L.argmax(-1)==t).float().cpu().numpy(); ce[sel] = F.cross_entropy(L, t, reduction='none').cpu().numpy()
    model.cfg.pad_mode = 'faithful'
    return hit, ce, rows
res = {}
for pm_ in ['faithful', 'mask_keys']:
    for n in [60, 100]:
        h, c, rows = run(pm_, n)
        res[(pm_, n)] = (h, c, npk[rows])
bins = [(3,10),(11,20),(21,40),(41,60)]
print('top1 / CE by real-peak count (<=60 kept); rows = pad_mode@n_pad_slots')
for key,(h,c,k) in res.items():
    print(f'{key[0]:10s}@{key[1]:3d}  all top1 {h.mean():.4f} CE {c.mean():.3f} | ' + '  '.join(f'[{a}-{b}] {h[(k>=a)&(k<=b)].mean():.4f}/{c[(k>=a)&(k<=b)].mean():.2f} (n={((k>=a)&(k<=b)).sum()})' for a,b in bins))
# attention mass that real queries put on pad keys (faithful mode, layer by layer)
S, rows, toks, true = masked(ids[:300], 60, 0)
x = S.to('cuda')
with torch.no_grad():
    pad = x[...,0]==0
    xx, Ff = model.embed(x.float())
    s_ = Ff.sum(-1); B, n = pad.shape
    bias = (-s_)[:,None,None,:].expand(B,1,n,n).masked_fill(pad[:,None,:,None],0.0)
    te = model.transformer_encoder
    h_ = xx
    for i in range(te.n_layers):
        a = te.atts[i]; y = te.scales[2*i](h_)
        q,k,v = a.qkv(y)
        att = torch.softmax((q.float()@k.float().transpose(-1,-2))*a.hd**-0.5 + bias, -1)  # (B,H,n,n)
        realq = (~pad)[:,None,:,None].float()
        mass_pad = (att*pad[:,None,None,:].float()).sum(-1)       # (B,H,n)
        frac_pads = pad.float().mean(1)                              # fraction of pad tokens per spectrum
        m = (mass_pad*(~pad)[:,None,:].float()).sum()/((~pad)[:,None,:].float().sum()*a.h)
        print(f'layer {i}: mean attention mass of real queries on pad keys {float(m):.3f} (pad token fraction {float(frac_pads.mean()):.3f})')
        h_ = te._layer(i, h_, bias.contiguous(), pad[:,None,:,None])
