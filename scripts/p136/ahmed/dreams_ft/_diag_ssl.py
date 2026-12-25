import os, sys, time, json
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

def run(S, rows, toks):
    with torch.no_grad():
        o = model(torch.from_numpy(S).to(dev))
        L = model.ssl_logits(o[torch.as_tensor(rows,device=dev), torch.as_tensor(toks,device=dev)]).float()
    return L.argmax(-1).cpu().numpy(), F.softmax(L,-1).max(-1).values.cpu().numpy()

# 1) mask exactly one peak per spectrum: the one closest to the precursor m/z (if within 0.02 Da), intensity kept
for inten_mode in ['keep', 'minus1', 'zero']:
    S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i+1]], IT[off[i]:off[i+1]], meta.precursor_mz.values[i], 60) for i in ids])
    rows, toks, true = [], [], []
    for r in range(len(S)):
        real = np.where(S[r,1:,0]>0)[0]+1
        d = np.abs(S[r,real,0]-S[r,0,0])
        j = real[np.argmin(d)]
        if d.min() < 0.02:
            rows.append(r); toks.append(j); true.append(S[r,j,0]); S[r,j,0] = -1
            if inten_mode=='minus1': S[r,j,1] = -1
            if inten_mode=='zero': S[r,j,1] = 0
    pb, pp = run(S, np.array(rows), np.array(toks))
    tb = np.floor(np.array(true)/0.05).astype(int)
    print(f'precursor-peak masked ({inten_mode} intensity): n={len(rows)} top1 {np.mean(pb==tb):.3f} |pred-true|<0.5Da {np.mean(np.abs((pb+0.5)*0.05-np.array(true))<0.5):.3f} mean p {pp.mean():.3f}')
    if inten_mode=='keep':
        print('  examples true/pred:', [(round(float(t),3), round(float((b+0.5)*0.05),3)) for t,b in zip(true[:12], pb[:12])])

# 2) mask one random peak per spectrum (uniform), report |pred - true| distribution and pred-bin histogram
S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i+1]], IT[off[i]:off[i+1]], meta.precursor_mz.values[i], 60) for i in ids])
g = np.random.default_rng(3); rows, toks, true = [], [], []
for r in range(len(S)):
    real = np.where(S[r,1:,0]>0)[0]+1; j = g.choice(real); rows.append(r); toks.append(j); true.append(S[r,j,0]); S[r,j,0] = -1
pb, pp = run(S, np.array(rows), np.array(toks)); true = np.array(true); pm = (pb+0.5)*0.05
print('single random masked peak: top1 %.3f, nominal %.3f, median |err| %.2f Da, pred>prec frac %.3f' % (np.mean(pb==np.floor(true/0.05)), np.mean(np.abs(pm-true)<0.5), np.median(np.abs(pm-true)), np.mean(pm > meta.precursor_mz.values[ids][rows]+1)))
print('  examples (prec, true, pred):', [(round(float(meta.precursor_mz.values[ids][r]),2), round(float(t),3), round(float(p),3)) for r,t,p in zip(rows[:15], true[:15], pm[:15])])
# 3) decoding UNMASKED tokens through ff_out (not trained for, but informative about m/z content)
S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i+1]], IT[off[i]:off[i+1]], meta.precursor_mz.values[i], 60) for i in ids])
rows = np.repeat(np.arange(len(S)), 1); toks = np.array([np.where(S[r,1:,0]>0)[0][0]+1 for r in range(len(S))])
pb, pp = run(S, rows, toks); true = S[rows, toks, 0]
print('unmasked token decode: top1 %.3f nominal %.3f' % (np.mean(pb==np.floor(true/0.05)), np.mean(np.abs((pb+0.5)*0.05-true)<0.5)))
