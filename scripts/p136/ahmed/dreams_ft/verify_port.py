"""Verify the DreaMS port against (a) the ORIGINAL DreaMS modules (layers.py / fourier_features.py / feed_forward.py from
the cloned MIT repo in work/analysis/research_dreams/dreams_src, which materialise the B x n x n x 980 Graphormer tensor)
and (b) the port's own 'direct' path; float64 on CPU (exact-math check) and float32 on GPU (practical check), plus
the bf16-autocast deviation that fine-tuning will use.  Also reports the checkpoint key mapping and the Graphormer
bias magnitudes.

python work/analysis/dreams_ft/verify_port.py  > work/analysis/dreams_ft/logs/verify_port.log
"""
import os, sys, time, json, types, importlib.util
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, 'work/analysis/dreams_ft'); sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, torch.nn as nn
torch.set_num_threads(4)
import dreams_model as dm

CKPT = 'data/external/dreams/ssl_model.ckpt'
SRC = 'work/analysis/research_dreams/dreams_src'
OUT = 'work/analysis/dreams_ft'
res = {}

# ------------------------------------------------------------------ original modules (reference implementation)
for name in ['dreams', 'dreams.utils', 'dreams.utils.misc']:
    sys.modules.setdefault(name, types.ModuleType(name))     # feed_forward.py imports dreams.utils.misc (unused path)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


orig_layers = _load('orig_layers', f'{SRC}/layers.py')
orig_ff = _load('orig_feed_forward', f'{SRC}/feed_forward.py')
orig_fourier = _load('orig_fourier', f'{SRC}/fourier_features.py')


class OrigDreaMS(nn.Module):
    """dreams.models.dreams.dreams.DreaMS minus Lightning: same submodules, same forward (charge_feature False,
    Fourier features, non-parametrised graphormer_mz_diffs, custom TransformerEncoder)."""

    def __init__(self, args):
        super().__init__()
        self.fourier_enc = orig_fourier.FourierFeatures(strategy=args.fourier_strategy, num_freqs=args.fourier_num_freqs,
                                                        x_min=dm.X_MIN, x_max=dm.MAX_MZ, trainable=args.fourier_trainable)
        self.ff_fourier = orig_ff.FeedForward(in_dim=self.fourier_enc.num_features(), out_dim=args.d_fourier,
                                              dropout=args.dropout, depth=args.ff_fourier_depth,
                                              hidden_dim=args.ff_fourier_d, bias=not args.no_ffs_bias)
        self.ff_peak = orig_ff.FeedForward(in_dim=2, hidden_dim=args.d_peak, out_dim=args.d_peak,
                                           depth=args.ff_peak_depth, dropout=args.dropout, bias=not args.no_ffs_bias)
        self.transformer_encoder = orig_layers.TransformerEncoder(args)
        self.ff_out = orig_ff.FeedForward(in_dim=args.d_model, hidden_dim=args.d_model, depth=args.ff_out_depth,
                                          act_last=False, out_dim=dm.N_HOT, dropout=args.dropout, bias=True)
        self.ro_out = nn.Linear(2 * args.d_model, 1, bias=False)

    def forward(self, spec):
        padding_mask = spec[:, :, 0] == 0
        peak_embs = self.ff_peak(spec / torch.tensor([dm.MAX_MZ, 1.], device=spec.device, dtype=spec.dtype))
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        spec = torch.cat([peak_embs, fourier_features], dim=-1)
        graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)
        return self.transformer_encoder(spec, padding_mask, graphormer_dists)


t0 = time.time()
ck = dm.load_lightning_ckpt(CKPT)
args = ck['hyper_parameters']['args']
ref = OrigDreaMS(args)
r = ref.load_state_dict({k: v.clone() for k, v in ck['state_dict'].items()}, strict=True)
res['reference_strict_load'] = dict(missing=list(r.missing_keys), unexpected=list(r.unexpected_keys))
port = dm.DreaMSBackbone(dm.BackboneCfg(ssl_heads=True))
rep = dm.load_ssl_state(port, CKPT)
res['port_load_report'] = {k: v for k, v in rep.items() if k != 'ckpt_args'}
res['ckpt_args'] = rep['ckpt_args']
n_backbone = sum(p.numel() for n, p in port.named_parameters() if not n.startswith(('ff_out', 'ro_out')))
n_all = sum(p.numel() for p in port.parameters())
res['params'] = dict(backbone=n_backbone, with_ssl_heads=n_all)
print(json.dumps(res, indent=1, default=str), flush=True)
del ck

# ------------------------------------------------------------------ test batch: real positive-mode spectra
meta = pd.read_parquet('work/spec_meta.parquet', columns=['mode', 'precursor_mz', 'n_clean', 'adduct'])
off = np.load('work/spec_off.npy'); MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_it.npy', mmap_mode='r')
rng = np.random.default_rng(0)
cand = np.where((meta['mode'].values == 1) & (meta.precursor_mz.values <= 1000) & (meta.n_clean.values >= 2))[0]
# mix of sparse / dense spectra so that padding (few peaks) and truncation (>60 peaks) both occur
dense = cand[meta.n_clean.values[cand] > 60]; sparse = cand[meta.n_clean.values[cand] <= 10]
pick = np.concatenate([rng.choice(cand, 10, replace=False), rng.choice(dense, 3, replace=False), rng.choice(sparse, 3, replace=False)])


def batch_for(ids, n_peaks=60, mask_frac=0.3, seed=1):
    g = np.random.default_rng(seed)
    S = np.stack([dm.dreams_preprocess(MZ[off[i]:off[i + 1]], IT[off[i]:off[i + 1]], meta.precursor_mz.values[i], n_peaks) for i in ids])
    # also exercise the SSL mask token (m/z = -1) on a few peaks
    for r in range(len(S)):
        real = np.where(S[r, 1:, 0] > 0)[0] + 1
        k = max(1, int(round(mask_frac * len(real))))
        S[r, g.choice(real, k, replace=False), 0] = -1.0
    return torch.from_numpy(S)


spec = batch_for(pick)
res['batch'] = dict(B=int(spec.shape[0]), n_tokens=int(spec.shape[1]), real_peaks=[int((spec[b, 1:, 0] != 0).sum()) for b in range(len(spec))])


def cmp(a, b):
    d = (a - b).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), max_rel=float((d / b.abs().clamp(min=1e-3)).max()),
                ref_absmax=float(b.abs().max()))


@torch.no_grad()
def run_all(dtype, device):
    ref.to(device=device, dtype=dtype).eval(); port.to(device=device, dtype=dtype).eval()
    x = spec.to(device=device, dtype=dtype)
    out = {}
    o_ref = ref(x); l_ref = ref.ff_out(o_ref)
    port.cfg.graphormer = 'direct'; o_dir = port(x); l_dir = port.ssl_logits(o_dir)
    port.cfg.graphormer = 'key'; o_key = port(x); l_key = port.ssl_logits(o_key)
    real = (x[..., 0] != 0)            # compare non-padded tokens (padded rows are uniform-attention garbage in all)
    out['tokens_direct_vs_original'] = cmp(o_dir[real], o_ref[real])
    out['tokens_key_vs_original'] = cmp(o_key[real], o_ref[real])
    out['tokens_key_vs_original_incl_pad'] = cmp(o_key, o_ref)
    out['ssl_logits_key_vs_original'] = cmp(l_key[real], l_ref[real])
    out['ssl_argmax_agree'] = float((l_key[real].argmax(-1) == l_ref[real].argmax(-1)).float().mean())
    out['precursor_emb_cos_min'] = float(torch.nn.functional.cosine_similarity(o_key[:, 0], o_ref[:, 0], dim=-1).min())
    return out, o_ref


t1 = time.time()
res['float64_cpu'], _ = run_all(torch.float64, 'cpu')
print('float64 cpu', json.dumps(res['float64_cpu'], indent=1), f'{time.time()-t1:.0f}s', flush=True)
dev = 'cuda'
t1 = time.time()
res['float32_gpu'], o_ref32 = run_all(torch.float32, dev)
print('float32 gpu', json.dumps(res['float32_gpu'], indent=1), f'{time.time()-t1:.0f}s', flush=True)

# ------------------------------------------------------------------ Graphormer bias magnitude + bf16 autocast deviation
with torch.no_grad():
    x = spec.to(dev)
    port.to(dev).float().eval()
    _, Ff = port.embed(x)
    s = Ff.sum(-1)
    real = x[..., 0] > 0
    sr = s[real]
    spread = torch.stack([(s[b][real[b]].max() - s[b][real[b]].min()) for b in range(len(s))])
    res['graphormer_s'] = dict(s_real_min=float(sr.min()), s_real_max=float(sr.max()), s_real_std=float(sr.std()),
                               s_pad=float(s[~(x[..., 0] != 0)].mean()) if (~(x[..., 0] != 0)).any() else None,
                               s_mask_token=float(s[x[..., 0] == -1].mean()),
                               within_spectrum_spread_median=float(spread.median()), within_spectrum_spread_max=float(spread.max()))
    for tag, kw in [('bf16_autocast_fp32_fourier_fp32_attn', dict(fourier_fp32=True, attn_fp32=True)),
                    ('bf16_autocast_bf16_fourier_ffn_fp32_attn', dict(fourier_fp32=False, attn_fp32=True)),
                    ('bf16_autocast_fp32_fourier_bf16_attn', dict(fourier_fp32=True, attn_fp32=False))]:
        port.cfg.fourier_fp32 = kw['fourier_fp32']
        for a in port.transformer_encoder.atts:
            a.fp32 = kw['attn_fp32']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = port(x)
            lg = port.ssl_logits(o).float()
        lr_ = port.ssl_logits(o_ref32)
        m = real
        res[tag] = dict(tokens=cmp(o.float()[m], o_ref32[m]),
                        prec_emb_cos_min=float(torch.nn.functional.cosine_similarity(o.float()[:, 0], o_ref32[:, 0], dim=-1).min()),
                        ssl_argmax_agree_vs_fp32=float((lg[m].argmax(-1) == lr_[m].argmax(-1)).float().mean()))
        print(tag, json.dumps(res[tag]), flush=True)
    port.cfg.fourier_fp32 = True
    for a in port.transformer_encoder.atts:
        a.fp32 = True

# ------------------------------------------------------------------ chunked Fourier embed == unchunked
with torch.no_grad():
    port.to(dev).float().eval(); port.cfg.graphormer = 'key'
    xs = spec.to(dev)
    port.cfg.fourier_chunk = 0; o_full = port(xs)
    port.cfg.fourier_chunk = 100; o_chunk = port(xs)
    port.cfg.fourier_chunk = 4096
res['fourier_chunked_vs_full_maxabs'] = float((o_full - o_chunk).abs().max())
print('fourier chunked vs full max abs', res['fourier_chunked_vs_full_maxabs'], flush=True)

# ------------------------------------------------------------------ DreamsFP interface: fpnet.collate path == dreams_collate path
from casmi import fpnet
fp, _rep = dm.build_dreams_fp(10226, CKPT, n_peaks=100, verbose=False)
fp.to(dev).eval()
items = []
for i in pick[:8]:
    pm, pi = fpnet.prep_peaks(MZ[off[i]:off[i + 1]], IT[off[i]:off[i + 1]], meta.precursor_mz.values[i])
    items.append(dict(mz=pm, it=pi, prec=float(meta.precursor_mz.values[i]), adduct_ix=0, ce=20.0, ce_known=1.0,
                      n_merged=1, mode=float(1 if i % 2 else -1)))
with torch.no_grad():
    inp = fpnet.collate(items, dev)
    z1, e1 = fp(*inp)
    z2, e2 = fp.forward_spec(*dm.dreams_collate(items, dev, n_peaks=100))
    s1 = dm.fp_to_dreams_spec(inp[0], inp[1], inp[2], inp[3], inp[8], 100, True)
    s2 = dm.dreams_collate(items, dev, n_peaks=100)[0]
    k1 = torch.sort(s1[:, 1:, 0], 1).values; k2 = torch.sort(s2[:, 1:, 0], 1).values
res['collate_paths'] = dict(spec_mz_maxdiff=float((k1 - k2).abs().max()), prec_maxdiff=float((s1[:, 0] - s2[:, 0]).abs().max()),
                            logits_maxdiff=float((z1 - z2).abs().max()), logits_absmax=float(z1.abs().max()))
res['dreams_fp_params'] = dict(total=sum(p.numel() for p in fp.parameters()),
                               new=sum(p.numel() for n, p in fp.named_parameters() if not n.startswith('backbone.')))
print('collate paths', res['collate_paths'], res['dreams_fp_params'], flush=True)
res['secs'] = round(time.time() - t0)
os.makedirs(f'{OUT}/logs', exist_ok=True)
json.dump(res, open(f'{OUT}/verify_port.json', 'w'), indent=1, default=str)
print('wrote', f'{OUT}/verify_port.json', 'maxmem GB %.2f' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
