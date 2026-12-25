"""Fidelity check of the DreaMS port with its own SSL head: masked-peak m/z bin prediction on our training spectra.

Protocol = DreaMS repo (dreams/utils/data.py MaskedSpectraDataset + SpectrumPreprocessor, dreams/utils/spectra.py,
read from github.com/pluskal-lab/DreaMS) with the ckpt hparams:
  * spectrum: top-60 peaks by intensity, zero-padded to 60, intensities relative to the max, precursor (m/z, 1.1)
    prepended (never masked); GeMS format-A-like subset: positive mode, precursor <= 1000, 3..128 peaks,
    intensity amplitude (max/min) >= 20
  * maskable peaks: 0 < intensity < 1 (the base peak and the precursor are never masked)
  * n_masks = max(2, round(0.3 * n_maskable)); if n_maskable > n_masks sample n_masks proportionally to intensity
    without replacement, else mask all maskable peaks; masked m/z -> -1, intensity kept (mask_mz_hot)
  * target class = round(m/z / 0.05) clamped to 19,999 (su.to_classes uses torch.round); accuracy = argmax match,
    loss = focal loss gamma 5 (the ckpt's 'Val loss' 2.6004 = 0.8 * focal + 0.2 * retention-order BCE).
R independent mask draws per spectrum.  Variants isolate the port's design choices; negative-mode spectra (never seen
in pre-training) are scored unshifted and with the +2H shift used by DreamsFP; 'legacy' = our first protocol
(base peak maskable, floor bins) for reference.  Also: same- vs different-structure cosine AUC of the embeddings.

python work/analysis/dreams_ft/ssl_check.py > work/analysis/dreams_ft/logs/ssl_check.log
"""
import os, sys, time, json
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, 'work/analysis/dreams_ft'); sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
torch.set_num_threads(4)
import dreams_model as dm

N_SPEC = 500; R = 10; SEED = 0; GAMMA = 5.0
dev = 'cuda'
t0 = time.time()
meta = pd.read_parquet('work/spec_meta.parquet', columns=['sid', 'mode', 'precursor_mz', 'n_clean', 'adduct', 'lib', 'instr'])
off = np.load('work/spec_off.npy'); MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_it.npy', mmap_mode='r')
sp = pd.read_parquet('work/split.parquet', columns=['sid', 'fold'])
fold = np.full(int(meta.sid.max()) + 1, 'train', dtype=object); fold[sp.sid.values] = sp.fold.values
is_train = (meta.sid.values >= 0) & (fold[np.maximum(meta.sid.values, 0)] == 'train')
amp = np.zeros(len(meta))
nz = np.diff(off) > 0
mx = np.maximum.reduceat(np.asarray(IT), off[:-1][nz]); mn = np.minimum.reduceat(np.asarray(IT), off[:-1][nz])
amp[nz] = mx / np.maximum(mn, 1e-12)
base = is_train & (meta.precursor_mz.values <= 1000) & (meta.n_clean.values >= 3) & (meta.n_clean.values <= 128) & (amp >= 20)
print('format-A-like train spectra: pos %d neg %d' % ((base & (meta['mode'].values == 1)).sum(), (base & (meta['mode'].values == -1)).sum()), flush=True)
rng = np.random.default_rng(SEED)
pos_ids = rng.choice(np.where(base & (meta['mode'].values == 1))[0], N_SPEC, replace=False)
neg_ids = rng.choice(np.where(base & (meta['mode'].values == -1))[0], N_SPEC, replace=False)

model = dm.DreaMSBackbone(dm.BackboneCfg(ssl_heads=True))
rep = dm.load_ssl_state(model, 'data/external/dreams/ssl_model.ckpt')
model.to(dev).eval()


def make_masked(ids, n_peaks=60, shift=0.0, r_seed=0, protocol='repo'):
    """-> spec (N, n+1, 2) with masks, rows, tokens, true m/z.  protocol 'repo' = MaskedSpectraDataset.get_spec
    (maskable 0 < i < 1, n = max(2, round(0.3 n_maskable)), all maskable if not more than n); 'legacy' = any real
    peak maskable incl. the base peak, n = max(1, round(0.3 n_real))."""
    g = np.random.default_rng(1000 + r_seed)
    S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i + 1]], IT[off[i]:off[i + 1]], meta.precursor_mz.values[i], n_peaks,
                                       mz_shift=shift) for i in ids])
    rows, toks, true = [], [], []
    for r in range(len(S)):
        if protocol == 'repo':
            cand_ = np.where((S[r, :, 1] > 0) & (S[r, :, 1] < 1))[0]
            k = max(2, int(round(len(cand_) * 0.3)))
            if len(cand_) > k:
                p = S[r, cand_, 1].astype(np.float64); p = p / p.sum()
                m = g.choice(cand_, k, replace=False, p=p)
            else:
                m = cand_
        else:
            real = np.where(S[r, 1:, 0] > 0)[0] + 1
            k = max(1, int(round(0.3 * len(real))))
            p = S[r, real, 1].astype(np.float64); p = p / p.sum()
            m = g.choice(real, k, replace=False, p=p)
        if len(m) == 0:
            continue
        true += list(S[r, m, 0]); rows += [r] * len(m); toks += list(m)
        S[r, m, 0] = -1.0
    return torch.from_numpy(S), np.array(rows), np.array(toks), np.array(true, np.float64)


@torch.no_grad()
def score(ids, n_peaks=60, shift=0.0, amp=False, bs=250, protocol='repo', **cfg):
    old = dict(graphormer=model.cfg.graphormer, pad_mode=model.cfg.pad_mode)
    for k, v in cfg.items():
        setattr(model.cfg, k, v)
    acc = dict(top1=[], top5=[], pm1=[], nominal=[], fl=[], ce=[], tb=[], pb=[], rank=[])
    for rr in range(R):
        S, rows, toks, true = make_masked(ids, n_peaks, shift, rr, protocol)
        if protocol == 'repo':
            tb = np.minimum(np.round(true / dm.HOT_BIN).astype(np.int64), dm.N_HOT - 1)
        else:
            tb = np.minimum(np.floor(true / dm.HOT_BIN).astype(np.int64), dm.N_HOT - 1)
        # intensity rank of each masked peak inside its spectrum (0 = base peak)
        L = []
        for s in range(0, len(S), bs):
            x = S[s:s + bs].to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                o = model(x)
            sel = (rows >= s) & (rows < s + bs)
            L.append(model.ssl_logits(o[torch.as_tensor(rows[sel] - s, device=dev), torch.as_tensor(toks[sel], device=dev)]).float())
        L = torch.cat(L)
        t = torch.as_tensor(tb, device=dev)
        lp = F.log_softmax(L, -1)
        lpt = lp.gather(1, t[:, None]).squeeze(1)
        pt = lpt.exp()
        top5 = L.topk(5, -1).indices
        pb = L.argmax(-1)
        acc['top1'].append((pb == t).float().cpu().numpy()); acc['top5'].append((top5 == t[:, None]).any(1).float().cpu().numpy())
        acc['pm1'].append(((pb - t).abs() <= 1).float().cpu().numpy())
        ctr = pb.double() * dm.HOT_BIN if protocol == 'repo' else (pb.double() + 0.5) * dm.HOT_BIN
        acc['nominal'].append(((ctr - torch.as_tensor(true, device=dev)).abs() < 0.5).float().cpu().numpy())
        acc['fl'].append((-(1 - pt) ** GAMMA * lpt).cpu().numpy()); acc['ce'].append((-lpt).cpu().numpy())
        acc['tb'].append(tb); acc['pb'].append(pb.cpu().numpy())
    for k, v in old.items():
        setattr(model.cfg, k, v)
    out = {k: float(np.concatenate(acc[k]).mean()) for k in ('top1', 'top5', 'pm1', 'nominal', 'fl', 'ce')}
    tb_all = np.concatenate(acc['tb'])
    vals, cnts = np.unique(tb_all, return_counts=True)
    out['most_frequent_bin_baseline'] = float(cnts.max() / len(tb_all))
    out['n_masked'] = int(len(tb_all))
    # per-draw spread of top-1
    per = [float(a.mean()) for a in acc['top1']]
    out['top1_draw_sd'] = float(np.std(per))
    out['_top1_vec'] = np.concatenate(acc['top1'])
    return out


res = dict(load=dict(missing=rep['missing'], unexpected=rep['unexpected'], ssl_heads=rep['ssl_head_keys']),
           n_spec=N_SPEC, draws=R, positive_ids_first=[int(x) for x in pos_ids[:5]])
variants = [
    ('pos_top60_fp32_faithful', dict(ids=pos_ids)),
    ('pos_top60_fp32_faithful_LEGACY_protocol', dict(ids=pos_ids, protocol='legacy')),
    ('pos_top60_bf16_faithful', dict(ids=pos_ids, amp=True)),
    ('pos_top60_fp32_mask_keys', dict(ids=pos_ids, pad_mode='mask_keys')),
    ('pos_top60_fp32_no_graphormer', dict(ids=pos_ids, graphormer='none')),
    ('pos_top100_fp32_faithful', dict(ids=pos_ids, n_peaks=100)),
    ('neg_top60_fp32_unshifted', dict(ids=neg_ids)),
    ('neg_top60_fp32_shift+2H', dict(ids=neg_ids, shift=2 * dm.PROTON)),
]
vecs = {}
for name, kw in variants:
    t1 = time.time()
    o = score(**kw)
    vecs[name] = o.pop('_top1_vec')
    res[name] = o
    print(f'{name:34s} top1 {o["top1"]:.4f} (draw sd {o["top1_draw_sd"]:.4f})  top5 {o["top5"]:.4f}  +-1bin {o["pm1"]:.4f}  '
          f'nominal {o["nominal"]:.4f}  FL {o["fl"]:.3f}  CE {o["ce"]:.3f}  mode-bin {o["most_frequent_bin_baseline"]:.4f}  '
          f'n {o["n_masked"]}  {time.time()-t1:.1f}s', flush=True)

# breakdown of the main variant by adduct / instrument family (positives)
S, rows, toks, true = make_masked(pos_ids, 60, 0.0, 0)
v0 = vecs['pos_top60_fp32_faithful'][:len(rows)]
ad = meta.adduct.values[pos_ids][rows]; ins = meta.instr.values[pos_ids][rows]
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
res['by_adduct'] = {a: dict(n=int((ad == a).sum()), top1=float(v0[ad == a].mean())) for a in pd.Series(ad).value_counts().index[:6]}
res['by_instr'] = {INSTR[k]: dict(n=int((ins == k).sum()), top1=float(v0[ins == k].mean())) for k in np.unique(ins)}
print('by adduct', res['by_adduct'], '\nby instrument', res['by_instr'], flush=True)

# ------------------------------------------------------------------ embedding sanity: same vs different structure
# DreaMS embeddings = output of the last FFN sub-layer at the precursor token (hook on transformer_encoder.ffs[-1]),
# we also report the final (LayerNorm'd) precursor token.
grp = pd.DataFrame(dict(i=np.where(base & (meta['mode'].values == 1))[0]))
grp['sid'] = meta.sid.values[grp.i]; grp['ad'] = meta.adduct.values[grp.i]
grp = grp[grp.ad == '[M+H]+']
multi = grp.groupby('sid').i.apply(list)
multi = multi[multi.apply(len) >= 2]
g2 = np.random.default_rng(5)
sids = g2.choice(multi.index.values, 1000, replace=False)
pa = np.array([g2.choice(multi[s], 2, replace=False) for s in sids])          # same-structure pairs
# different-structure pairs: random, and precursor-matched (<= 10 ppm, [M+H]+, different sid) isomer-like pairs
allm = grp.i.values; pm = meta.precursor_mz.values[allm]; o_ = np.argsort(pm); allm = allm[o_]; pm = pm[o_]
rand_b = g2.choice(allm, 1000)
iso = []
for a in pa[:, 0]:
    m = meta.precursor_mz.values[a]; lo = np.searchsorted(pm, m * (1 - 1e-5)); hi = np.searchsorted(pm, m * (1 + 1e-5))
    c = allm[lo:hi]; c = c[meta.sid.values[c] != meta.sid.values[a]]
    iso.append(g2.choice(c) if len(c) else -1)
iso = np.array(iso)
need = np.unique(np.concatenate([pa.ravel(), rand_b, iso[iso >= 0]]))
emb_ffn = {}
hook_out = {}
h = model.transformer_encoder.ffs[-1].register_forward_hook(lambda m_, i_, o_: hook_out.__setitem__('x', o_[:, 0].float()))
E1, E2 = [], []
with torch.no_grad():
    for s in range(0, len(need), 250):
        ids = need[s:s + 250]
        x = torch.from_numpy(np.stack([dm.dreams_preprocess(MZ[off[i]:off[i + 1]], IT[off[i]:off[i + 1]],
                                                            meta.precursor_mz.values[i], 60) for i in ids])).to(dev)
        o = model(x)
        E1.append(F.normalize(o[:, 0].float(), dim=-1).cpu()); E2.append(F.normalize(hook_out['x'], dim=-1).cpu())
h.remove()
E1 = torch.cat(E1).numpy(); E2 = torch.cat(E2).numpy()
pos_of = {int(v): k for k, v in enumerate(need)}


def binned(i):
    mz = np.asarray(MZ[off[i]:off[i + 1]], np.float64); it = np.sqrt(np.asarray(IT[off[i]:off[i + 1]], np.float64))
    v = {}
    for a, b in zip(np.round(mz / 0.01).astype(np.int64), it):
        v[a] = max(v.get(a, 0.0), b)
    return v


def cos_binned(a, b):
    va, vb = binned(a), binned(b)
    num = sum(va[k] * vb[k] for k in va.keys() & vb.keys())
    return num / (np.sqrt(sum(x * x for x in va.values())) * np.sqrt(sum(x * x for x in vb.values())) + 1e-12)


def auc(p, n):
    p = np.asarray(p); n = np.asarray(n)
    return float(((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()))


out_emb = {}
for tag, E in (('final_prec_token', E1), ('dreams_ffn_hook', E2)):
    cs = lambda a, b: float(E[pos_of[int(a)]] @ E[pos_of[int(b)]])
    same = [cs(a, b) for a, b in pa]
    rnd = [cs(a, b) for a, b in zip(pa[:, 0], rand_b)]
    isv = [cs(a, b) for a, b in zip(pa[:, 0], iso) if b >= 0]
    out_emb[tag] = dict(auc_same_vs_random=auc(same, rnd), auc_same_vs_isomer=auc(same, isv), n_iso=len(isv),
                        mean_cos_same=float(np.mean(same)), mean_cos_random=float(np.mean(rnd)), mean_cos_isomer=float(np.mean(isv)))
same_b = [cos_binned(a, b) for a, b in pa]
rnd_b = [cos_binned(a, b) for a, b in zip(pa[:, 0], rand_b)]
iso_b = [cos_binned(a, b) for a, b in zip(pa[:, 0], iso) if b >= 0]
out_emb['baseline_binned_cosine_0.01Da_sqrt'] = dict(auc_same_vs_random=auc(same_b, rnd_b), auc_same_vs_isomer=auc(same_b, iso_b))
res['embedding_auc'] = out_emb
print('embedding AUC', json.dumps(out_emb, indent=1), flush=True)
res['secs'] = round(time.time() - t0)
res['maxmem_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(res, open('work/analysis/dreams_ft/ssl_check.json', 'w'), indent=1, default=str)
print('done', res['secs'], 's, maxmem', res['maxmem_gb'], 'GB', flush=True)
