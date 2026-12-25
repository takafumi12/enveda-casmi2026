import os, sys, time, json, types
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)
sys.path.insert(0, 'work/analysis/dreams_ft'); sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
torch.set_num_threads(4)
import dreams_model as dm
dev='cuda'
meta = pd.read_parquet('work/spec_meta.parquet', columns=['sid', 'mode', 'precursor_mz', 'n_clean', 'adduct', 'lib', 'instr'])
off = np.load('work/spec_off.npy'); MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_it.npy', mmap_mode='r')
rng = np.random.default_rng(0)
base = (meta.precursor_mz.values <= 1000) & (meta.n_clean.values >= 3) & (meta['mode'].values == 1)
ids = rng.choice(np.where(base)[0], 500, replace=False)
model = dm.DreaMSBackbone(dm.BackboneCfg(ssl_heads=True)); dm.load_ssl_state(model, 'data/external/dreams/ssl_model.ckpt'); model.to(dev).eval()

def masked_set(seed=0, iso=False):
    g = np.random.default_rng(seed)
    S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i+1]], IT[off[i]:off[i+1]], meta.precursor_mz.values[i], 60) for i in ids])
    rows, toks, true = [], [], []
    for r in range(len(S)):
        real = np.where(S[r,1:,0]>0)[0]+1
        if iso:
            # add a 13C isotope peak of the base peak (if a free slot exists), mask only it
            free = np.where(S[r,1:,0]==0)[0]
            if len(free)==0: continue
            j0 = real[np.argmax(S[r,real,1])]; j = free[0]+1
            S[r,j,0] = S[r,j0,0]+1.003355; S[r,j,1] = 0.25*S[r,j0,1]
            rows.append(r); toks.append(j); true.append(S[r,j,0]); S[r,j,0] = -1; continue
        k = max(1, int(round(0.3*len(real)))); p = S[r,real,1]/S[r,real,1].sum()
        m = g.choice(real, k, replace=False, p=p)
        rows += [r]*k; toks += list(m); true += list(S[r,m,0]); S[r,m,0] = -1
    return torch.from_numpy(S), np.array(rows), np.array(toks), np.array(true)

@torch.no_grad()
def acc(fwd, iso=False):
    S, rows, toks, true = masked_set(iso=iso)
    o = fwd(S.to(dev))
    L = model.ssl_logits(o[torch.as_tensor(rows,device=dev), torch.as_tensor(toks,device=dev)]).float()
    pb = L.argmax(-1).cpu().numpy(); tb = np.floor(true/0.05).astype(int)
    return np.mean(pb==tb), np.mean(np.abs((pb+0.5)*0.05-true)<0.5)

def fwd_variant(order='peak_first', gsign=-1.0, gscale=1.0, fourier='std'):
    def f(spec):
        spec = spec.float(); pad = spec[...,0]==0
        mz = spec[...,[0]]
        if fourier=='std':
            fe = model.fourier_enc(mz)
        elif fourier=='no2pi':
            x = mz @ model.fourier_enc.b; fe = torch.cat([torch.cos(x), torch.sin(x)],-1)
        elif fourier=='sin_first':
            x = 2*torch.pi*mz @ model.fourier_enc.b; fe = torch.cat([torch.sin(x), torch.cos(x)],-1)
        Ff = model.ff_fourier(fe)
        pk = model.ff_peak(spec/spec.new_tensor([1000.,1.]))
        x = torch.cat([pk, Ff],-1) if order=='peak_first' else torch.cat([Ff, pk],-1)
        B,n = pad.shape
        s = Ff.sum(-1)*gscale
        bias = (gsign*s)[:,None,None,:].expand(B,1,n,n).masked_fill(pad[:,None,:,None],0.0).contiguous()
        return model.transformer_encoder(x, bias, pad[:,None,:,None])
    return f

print('faithful (port.forward)            top1 %.4f nominal %.4f' % acc(model))
print('faithful (variant fn, sanity)      top1 %.4f nominal %.4f' % acc(fwd_variant()))
print('concat order fourier-first         top1 %.4f nominal %.4f' % acc(fwd_variant(order='fourier_first')))
print('graphormer sign +s_j               top1 %.4f nominal %.4f' % acc(fwd_variant(gsign=+1.0)))
print('graphormer scaled 1/sqrt(128)      top1 %.4f nominal %.4f' % acc(fwd_variant(gscale=128**-0.5)))
print('fourier without 2pi                top1 %.4f nominal %.4f' % acc(fwd_variant(fourier='no2pi')))
print('fourier sin first                  top1 %.4f nominal %.4f' % acc(fwd_variant(fourier='sin_first')))
print('ISOTOPE test (faithful)            top1 %.4f nominal %.4f' % acc(model, iso=True))
