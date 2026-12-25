"""Fine-tune DreamsFP (DreaMS SSL backbone + adduct/CE/polarity conditioning + 10,226-bit f.z head).

Adapted from scripts/06_train_fpnet.py and work/analysis/fpnet_v2/ft.py:
  * same losses: BCE(z, fp) + lam * window-softmax contrastive (f.z over the positive + K +-10 ppm negatives)
    + mu * element MSE; same batch sampler, merge / peak-dropout / jitter augmentation (traindata.Data)
  * holdout-clean negatives: v2lib.NegSampler (lever 2; every np/nplib/syn/plusk/twin pool entry excluded from
    negatives and random decoys; arm control / trainneg / balanced); positives are train-fold only (Data default)
  * layer-wise LR (backbone 3e-5 as the DreaMS repo fine-tune, head/conditioning 3e-4, optional per-layer decay),
    linear warmup + cosine, AdamW, grad clip 1.0, EMA 0.999, bf16 autocast, optional gradient checkpointing
  * validation (EMA): window-MRR@25 on np-dev (np fold, timsTOF lib 9, np_split 'dev') single + merged and nplib
    (2,000 fixed single spectra); selection score = 0.5 np-dev single + 0.5 nplib single; np-lock never used.
    Plan kill rule: stop if np-dev single < 0.53 at step 10k (--kill_step / --kill_np_dev).
  * --max_minutes wall budget; --final_eval runs the frozen lever-2 Evaluator (v2lib) on the best EMA weights.

Pilot (plan lever 7: 20k x 128 at 60 peaks, holdout-clean negatives, kill rule at 10k, frozen evaluation at the end):
python work/analysis/dreams_ft/train_dreams_fp.py --name pilot60 --steps 20000 --bs 128 --n_peaks 60 --attn_bf16 \
       --max_minutes 240 --save_every 2000 --resume --final_eval
  add --grad_ckpt --mem_cap_gb 6 while another job holds the GPU (measured 4.5-5.4 GB at bs 128 with it).
Smoke test (as run):
python work/analysis/dreams_ft/train_dreams_fp.py --name smoke_p100_bs32 --steps 200 --bs 32 --n_peaks 100 --log_every 20 \
       --val_every 200 --n_val_nplib 500 --warm 50 --no_save --mem_cap_gb 6
"""
import os, sys, time, math, copy, argparse, json, threading, queue
ROOT = os.environ.get('P136_ROOT', 'C:/Users/omen/Desktop/envedaCasmi'); os.chdir(ROOT)   # p136: 実行の根を env で
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('NUMBA_NUM_THREADS', '2')
sys.path.insert(0, 'src'); sys.path.insert(0, 'work/analysis/fpnet_v2'); sys.path.insert(0, 'work/analysis/dreams_ft')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
torch.set_num_threads(4)
from casmi import fpnet
from casmi.traindata import Data, window_mrr
import dreams_model as dm

OUT_DIR = 'work/analysis/dreams_ft'
HOLD_FOLDS = ('np', 'nplib', 'syn', 'plusk', 'twin')
if 'P136_HOLD_FOLDS' in os.environ:   # p136: 測る版 R_m は fold を外さない (行の mask P136_ROW_EXCL で up1 の行にする)
    HOLD_FOLDS = tuple(x for x in os.environ['P136_HOLD_FOLDS'].split(',') if x)

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--n_peaks', type=int, default=100, help='top-n peaks (DreaMS: 60 pre-training, 100 fine-tuning)')
ap.add_argument('--lr_backbone', type=float, default=3e-5); ap.add_argument('--lr_head', type=float, default=3e-4)
ap.add_argument('--llrd', type=float, default=1.0, help='per-layer LR decay from the top transformer layer down')
ap.add_argument('--wd_backbone', type=float, default=0.01); ap.add_argument('--wd_head', type=float, default=0.05)
ap.add_argument('--warm', type=int, default=1000); ap.add_argument('--lr_end', type=float, default=0.05)
ap.add_argument('--freeze_steps', type=int, default=0, help='backbone LR = 0 for the first n steps (head warm-up)')
ap.add_argument('--K', type=int, default=63); ap.add_argument('--lam', type=float, default=1.0)
ap.add_argument('--mu', type=float, default=0.1); ap.add_argument('--merge_p', type=float, default=0.5)
ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--neg_arm', default='control', choices=['control', 'trainneg', 'balanced'])
ap.add_argument('--neg_shift', type=int, default=1, help='negative mode: m/z + 2H (1) or unshifted (0)')
ap.add_argument('--cond_target', default='prec', choices=['prec', 'all'])
ap.add_argument('--grad_ckpt', action='store_true'); ap.add_argument('--attn_bf16', action='store_true')
ap.add_argument('--fourier_bf16', action='store_true')
ap.add_argument('--dropout', type=float, default=0.1, help='backbone dropouts (pre-training value 0.1)')
ap.add_argument('--val_every', type=int, default=2000); ap.add_argument('--n_val_nplib', type=int, default=2000)
ap.add_argument('--kill_step', type=int, default=10000); ap.add_argument('--kill_np_dev', type=float, default=0.53)
ap.add_argument('--max_minutes', type=float, default=0.0, help='wall budget for the training loop (0 = none)')
ap.add_argument('--log_every', type=int, default=200)
ap.add_argument('--save_every', type=int, default=0, help='resume checkpoint every n steps (0 = never)')
ap.add_argument('--resume', action='store_true'); ap.add_argument('--no_save', action='store_true')
ap.add_argument('--final_eval', action='store_true', help='frozen v2lib Evaluator on the best EMA weights')
ap.add_argument('--ssl_ckpt', default='data/external/dreams/ssl_model.ckpt')
ap.add_argument('--prefetch', type=int, default=1)
ap.add_argument('--fourier_chunk', type=int, default=4096)
ap.add_argument('--out', default='', help='best-EMA checkpoint path (default work/analysis/dreams_ft/ckpt/<name>.pt)')
ap.add_argument('--mem_cap_gb', type=float, default=0.0, help='hard per-process CUDA memory cap (shared GPU)')
a = ap.parse_args()
print('args', vars(a), 'HOLD_FOLDS', HOLD_FOLDS, flush=True)   # p136: 引数の記録
dev = 'cuda'
if a.mem_cap_gb:
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
os.makedirs(f'{OUT_DIR}/ckpt', exist_ok=True); os.makedirs(f'{OUT_DIR}/evals', exist_ok=True)
t_start = time.time()
torch.manual_seed(a.seed)
torch.cuda.reset_peak_memory_stats()

# ---------------------------------------------------------------------------------------------- data + negatives
D = Data(dev, K=a.K, seed=a.seed, holdout_folds=HOLD_FOLDS)
try:
    from v2lib import NegSampler, pool_categories, Evaluator
    cat = pool_categories()
    neg = NegSampler(D.pmass, cat, a.neg_arm, a.K, seed=10_000 + a.seed)
    neg_src = f'v2lib.NegSampler({a.neg_arm})'
except ImportError:                                      # fallback: traindata negatives with holdout entries removed
    Evaluator = None
    pool = pd.read_parquet('work/pool_meta.parquet', columns=['key'])
    sp = pd.read_parquet('work/split.parquet', columns=['key', 'fold'])
    hold = pool.key.isin(set(sp.key.values[sp.fold.isin(HOLD_FOLDS)])).values
    cat = hold.astype(np.int8)
    clean = np.where(~hold)[0]
    orig_neg = D.negatives

    class _CleanNeg:
        stats = np.zeros(3, np.int64)

        def __call__(self, pos):
            out = orig_neg(pos)
            bad = hold[out]
            while bad.any():
                out[bad] = clean[D.rng.integers(0, len(clean), int(bad.sum()))]; bad = hold[out]
            return out
    neg = _CleanNeg(); neg_src = 'traindata.Data.negatives minus holdout pool entries'
D.negatives = neg
tr_pids = np.unique(D.sid2pid[D.sid[D.tr]])
assert (cat[tr_pids] != 1).all(), 'a positive is a holdout structure'
print(f'[dfp] negatives: {neg_src}; positives {len(tr_pids):,} train-fold structures, {len(D.tr):,} spectra', flush=True)

# validation sets (fixed): np-dev (plan protocol) if np_split.parquet exists, else np; nplib subset
nps_path = 'work/analysis/fpnet_v2/np_split.parquet'
np_all = np.where((D.fold[D.sid] == 'np') & (D.lib == 9))[0]
if os.path.exists(nps_path):
    nps = pd.read_parquet(nps_path)
    dev_sids = set(nps.sid.values[nps.split == 'dev'])
    np_dev_ids = np.array([i for i in np_all if D.sid[i] in dev_sids]); np_tag = 'np-dev'
else:
    np_dev_ids = np_all; np_tag = 'np'
if os.environ.get('P136_VAL_NPZ'):   # p136: 測る版 R_m の検証の組 (練習問題の構造ごと外した側の行、予測器と同じ組)
    vz = np.load(os.environ['P136_VAL_NPZ']); np_dev_ids = vz['np_ids']; np_tag = 'val-np'
rng_v = np.random.default_rng(123)
nplib_ids = np.where(D.fold[D.sid] == 'nplib')[0]
nplib_ids = rng_v.choice(nplib_ids, min(a.n_val_nplib, len(nplib_ids)), replace=False) if len(nplib_ids) else nplib_ids
if os.environ.get('P136_VAL_NPZ'):
    nplib_ids = vz['nplib_ids']
print(f'[dfp] val: {np_tag} {len(np_dev_ids)} spectra, nplib {len(nplib_ids)}', flush=True)

# ---------------------------------------------------------------------------------------------- model
bkw = dict(dropout=a.dropout, att_dropout=a.dropout, ff_dropout=a.dropout, residual_dropout=a.dropout,
           attn_fp32=not a.attn_bf16, fourier_fp32=not a.fourier_bf16, fourier_chunk=a.fourier_chunk)
model, load_rep = dm.build_dreams_fp(D.nbits, a.ssl_ckpt, n_peaks=a.n_peaks, neg_shift=bool(a.neg_shift),
                                     cond_target=a.cond_target, **bkw)
model.backbone.set_grad_checkpointing(a.grad_ckpt)
model.to(dev).train()
n_par = sum(p.numel() for p in model.parameters())
print(f'[dfp] params {n_par/1e6:.1f}M (backbone {sum(p.numel() for p in model.backbone.parameters())/1e6:.1f}M); '
      f'n_peaks {a.n_peaks}; grad_ckpt {a.grad_ckpt}; attn fp32 {not a.attn_bf16}; fourier fp32 {not a.fourier_bf16}', flush=True)
ema = copy.deepcopy(model).eval()
for p in ema.parameters():
    p.requires_grad_(False)

# layer-wise LR param groups (no weight decay on biases / norms / embeddings / 1-d params)
L = model.backbone.cfg.n_layers
groups = model.param_groups()
opt_groups = []
for g, plist in groups.items():
    if g == 'new':
        base_lr, wd = a.lr_head, a.wd_head
    elif g == 'backbone_embed':
        base_lr, wd = a.lr_backbone * a.llrd ** L, a.wd_backbone
    elif g == 'backbone_norm':
        base_lr, wd = a.lr_backbone, a.wd_backbone
    else:
        i = int(g.split('L')[1]); base_lr, wd = a.lr_backbone * a.llrd ** (L - 1 - i), a.wd_backbone
    dec = [p for n, p in plist if p.ndim >= 2 and 'emb' not in n.split('.')[-2]]
    nodec = [p for n, p in plist if not (p.ndim >= 2 and 'emb' not in n.split('.')[-2])]
    for ps, w in ((dec, wd), (nodec, 0.0)):
        if ps:
            opt_groups.append(dict(params=ps, lr=base_lr, weight_decay=w, base_lr=base_lr, is_backbone=g != 'new', name=g))
opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8, fused=True)
start = 0
out = a.out or f'{OUT_DIR}/ckpt/{a.name}.pt'; last = out.replace('.pt', '_last.pt')
if a.resume and os.path.exists(last):
    ck = torch.load(last, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt'])
    start = ck['step']; resumed_best = (ck.get('best', -1.0), ck.get('best_val'))
    print('[dfp] resumed at', start, 'best', resumed_best[0], flush=True)


def lr_scale(s):
    if s < a.warm:
        return (s + 1) / a.warm
    p = min(1.0, (s - a.warm) / max(1, a.steps - a.warm))
    return a.lr_end + (1 - a.lr_end) * 0.5 * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------------------------------------- batch prefetch
q = queue.Queue(maxsize=3); stop = threading.Event()


def producer():
    while not stop.is_set():
        ids = D.sample_ids(a.bs)
        b = D.batch(ids, a.merge_p, True)
        while not stop.is_set():
            try:
                q.put((ids, b), timeout=0.5); break
            except queue.Full:
                pass


if a.prefetch:
    th = threading.Thread(target=producer, daemon=True); th.start()


def next_batch():
    if a.prefetch:
        return q.get()
    ids = D.sample_ids(a.bs)
    return ids, D.batch(ids, a.merge_p, True)


@torch.no_grad()
def validate(m):
    r = {}
    r[f'{np_tag}'] = window_mrr(m, D, np_dev_ids, dev)[0]
    r[f'{np_tag}_merged'] = window_mrr(m, D, np_dev_ids, dev, merged=True)[0]
    r['nplib'] = window_mrr(m, D, nplib_ids, dev)[0]
    m.eval()
    r['score'] = 0.5 * r[np_tag] + 0.5 * r['nplib']
    return r


# ---------------------------------------------------------------------------------------------- training loop
ema_p = [p for p in ema.parameters()]; mod_p = [p for p in model.parameters()]
nb = D.nbits
acc = torch.zeros(5, device=dev); n_acc = 0
hist = []; best = -1.0; best_val = None; stop_reason = 'steps'
kill_checked = bool(a.resume and start >= a.kill_step > 0)   # resumed past the kill step: already decided
if a.resume and start > 0:
    best, best_val = resumed_best
t0 = time.time(); t_last = t0; step = start; seen = 0
for step in range(start, a.steps):
    sc_ = lr_scale(step)
    for g_ in opt.param_groups:
        frozen = g_['is_backbone'] and step < a.freeze_steps
        g_['lr'] = 0.0 if frozen else g_['base_lr'] * sc_
    ids, (inp, pos, cand) = next_batch()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z, el = model(*inp)
    z = z.float(); el = el.float()
    lb = F.binary_cross_entropy_with_logits(z, fpnet.unpack_gpu(D.PFP[pos], nb))
    FPc = fpnet.unpack_gpu(D.PFP[cand], nb)                                      # (B, K+1, nbits)
    raw = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)
    sc = (raw - raw.mean(1, keepdim=True)) / math.sqrt(nb)
    lc = F.cross_entropy(sc, torch.zeros(len(ids), dtype=torch.long, device=dev))
    le = F.mse_loss(el, D.elem[pos])
    loss = lb + a.lam * lc + a.mu * le
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if torch.isfinite(gn):                                   # skip non-finite steps (one sync per step, as 06)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_mul_(ema_p, d); torch._foreach_add_(ema_p, mod_p, alpha=1 - d)
    else:
        print(f'non-finite grad at step {step}, skipped', flush=True)
    seen += len(ids)
    acc += torch.stack([lb.detach(), lc.detach(), le.detach(), (sc.argmax(1) == 0).float().mean(), gn.detach().float()])
    n_acc += 1
    if (step + 1) % a.log_every == 0 or step + 1 == a.steps:
        v = (acc / max(n_acc, 1)).tolist(); now = time.time()
        rate = n_acc * a.bs / max(now - t_last, 1e-6)
        lr_bb = max(g_['lr'] for g_ in opt.param_groups if g_['is_backbone'])
        lr_hd = max(g_['lr'] for g_ in opt.param_groups if not g_['is_backbone'])
        rec = dict(step=step + 1, bce=v[0], ctr=v[1], el=v[2], top1=v[3], gnorm=v[4], lr_bb=lr_bb, lr_head=lr_hd,
                   spec_s=rate, secs=now - t0, maxmem_gb=torch.cuda.max_memory_allocated() / 1e9,
                   reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
        hist.append(rec)
        print(f"step {step+1} bce {v[0]:.4f} ctr {v[1]:.4f} top1 {v[3]:.3f} el {v[2]:.4f} gn {v[4]:.2f} "
              f"lr {lr_bb:.1e}/{lr_hd:.1e} {now-t0:.0f}s {rate:.0f} spec/s maxmem {rec['maxmem_gb']:.2f}/{rec['reserved_gb']:.2f} GB",
              flush=True)
        acc.zero_(); n_acc = 0; t_last = now
    if a.val_every and ((step + 1) % a.val_every == 0 or step + 1 == a.steps):
        tv = time.time(); r = validate(ema); torch.cuda.empty_cache()
        tag = ' <- best' if r['score'] > best else ''
        print(f"  VAL step {step+1}: {np_tag} {r[np_tag]:.4f} {np_tag}-merged {r[np_tag+'_merged']:.4f} nplib {r['nplib']:.4f} "
              f"({time.time()-tv:.0f}s){tag}", flush=True)
        hist.append(dict(step=step + 1, val=r))
        if r['score'] > best:
            best = r['score']; best_val = r
            if not a.no_save:
                dm.save_dreams_fp(out, ema, step + 1, extra=dict(val=r, args=vars(a)))
        # REVIEW FIX: first validation at/after kill_step decides (the original '==' never fired when val_every does
        # not divide kill_step, or when validation was skipped at exactly that step)
        if a.kill_step and not kill_checked and step + 1 >= a.kill_step:
            kill_checked = True
            if r[np_tag] < a.kill_np_dev:
                stop_reason = f'kill rule: {np_tag} {r[np_tag]:.4f} < {a.kill_np_dev} at step {step+1}'; print(stop_reason, flush=True)
                break
    if a.save_every and (step + 1) % a.save_every == 0 and not a.no_save:
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step + 1,
                        best=best, best_val=best_val), last)
    if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
        stop_reason = f'max_minutes {a.max_minutes} reached at step {step+1}'; print(stop_reason, flush=True)
        break
train_secs = time.time() - t0
stop.set()
steps_done = step + 1 - start
if a.val_every and (not hist or 'val' not in hist[-1]):
    r = validate(ema); print(f"  VAL final step {step+1}: {r}", flush=True)
    if r['score'] > best:
        best = r['score']; best_val = r
        if not a.no_save:
            dm.save_dreams_fp(out, ema, step + 1, extra=dict(val=r, args=vars(a)))
summary = dict(name=a.name, args=vars(a), steps_done=steps_done, spectra_seen=seen, train_secs=round(train_secs, 1),
               spec_per_s=round(seen / max(train_secs, 1e-6), 1), maxmem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
               reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2), stop_reason=stop_reason, best_val=best_val,
               neg_stats=getattr(neg, 'stats', np.zeros(3)).tolist(), load_missing=load_rep['missing'],
               load_unexpected=load_rep['unexpected'], hist=hist)
if hasattr(neg, 'stats') and isinstance(neg.stats, np.ndarray) and neg.stats.sum() > 0:
    assert neg.stats[1] == 0, 'holdout structure drawn as a negative'
if a.final_eval and not a.no_save and os.path.exists(out) and Evaluator is not None:
    del opt; torch.cuda.empty_cache()
    best_m = dm.load_dreams_fp(out, dev)
    ev = Evaluator(D, dev)
    res = ev.run(best_m, tag=a.name)
    res.to_parquet(f'{OUT_DIR}/evals/{a.name}.parquet', index=False)
    summary['final_eval'] = f'{OUT_DIR}/evals/{a.name}.parquet'
with open(f'{OUT_DIR}/runs.jsonl', 'a') as f:
    f.write(json.dumps({k: v for k, v in summary.items() if k != 'hist'}, default=str) + '\n')
json.dump(summary, open(f'{OUT_DIR}/logs/{a.name}_summary.json', 'w'), indent=1, default=str)
print('[dfp] done', json.dumps({k: summary[k] for k in ('steps_done', 'train_secs', 'spec_per_s', 'maxmem_gb', 'reserved_gb',
                                                         'stop_reason', 'neg_stats')}, default=str), flush=True)
os._exit(0)                                                   # do not wait for the daemon prefetch thread
