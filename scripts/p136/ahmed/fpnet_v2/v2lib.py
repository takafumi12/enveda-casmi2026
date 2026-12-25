"""FPNet-v2 (lever 2) shared code: holdout-clean negative samplers, frozen evaluation, weights, paired bootstrap.

Pool categories (per pool pid): 0 = train-fold structure (can be a positive), 1 = holdout-fold structure
(np, nplib, syn, plusk, twin -> never a positive, never a negative), 2 = COCONUT-only.
"""
import os, sys, math, time
ROOT = os.environ.get('P136_ROOT', 'C:/Users/omen/Desktop/envedaCasmi')   # p136
if ROOT + '/src' not in sys.path:
    sys.path.insert(0, ROOT + '/src')
import numpy as np, pandas as pd, torch
from casmi import fpnet
from casmi.spectra import merge_spectra

V2 = ROOT + '/work/analysis/fpnet_v2'
HOLD_FOLDS = ('np', 'nplib', 'syn', 'plusk', 'twin')
if 'P136_HOLD_FOLDS' in os.environ:   # p136: train_dreams_fp と同じ (全 train の view・測る版は fold を外さない)
    HOLD_FOLDS = tuple(x for x in os.environ['P136_HOLD_FOLDS'].split(',') if x)
TAN_EDGES = (0.5, 0.8)          # Tanimoto-to-truth bins [0,.5) [.5,.8) [.8,1]
CAT_NAMES = ('seen', 'hold', 'coco')


def pool_categories():
    pool = pd.read_parquet(ROOT + '/work/pool_meta.parquet')
    if 'src' not in pool.columns:   # p136: pool_v1 の meta に src が無い。train の構造 = 0、それ以外 (COCONUT だけ) = 2 (control の負例では cat != 1 だけが効く)
        tk = set(pd.read_parquet(ROOT + '/work/train_structs.parquet', columns=['key']).key.values)
        pool['src'] = np.where(pool.key.isin(tk).values, 0, 2)
    sp = pd.read_parquet(ROOT + '/work/split.parquet')
    if 'key' not in sp.columns:   # p136: work_m の split は空 (sid・fold だけ、fold を持たない)。fold を外さないときだけ通す
        assert len(sp) == 0 and not HOLD_FOLDS, ('split に key が無いのに fold を外す指定', len(sp), HOLD_FOLDS)
        hold_keys = set()
    else:
        hold_keys = set(sp.key.values[sp.fold.isin(HOLD_FOLDS)])
    hold = pool.key.isin(hold_keys).values
    src = pool.src.values
    assert not (hold & (src == 2)).any()
    cat = np.where(src == 2, 2, 0).astype(np.int8)
    cat[hold] = 1
    return cat


class NegSampler:
    """Holdout-clean +-10 ppm window negatives (sampled with replacement, like traindata.Data.negatives).
    arm control  : all non-holdout pool entries (train-fold structures + COCONUT-only)
    arm trainneg : train-fold structures only
    arm balanced : per window K-K//2 from train-fold structures and K//2 from COCONUT-only structures
    Each block: window of its sub-pool minus the positive; if empty -> random decoys of that sub-pool;
    if fewer than 7 eligible entries -> half of the block random decoys of that sub-pool (as the original n<8 rule)."""

    def __init__(self, pmass, cat, arm, K, seed, ppm=10.0):
        self.rng = np.random.default_rng(seed); self.K = K; self.arm = arm; self.ppm = ppm
        self.pmass = pmass
        if arm == 'control':
            subs = [(np.where(cat != 1)[0], K)]
        elif arm == 'trainneg':
            subs = [(np.where(cat == 0)[0], K)]
        elif arm == 'balanced':
            subs = [(np.where(cat == 0)[0], K - K // 2), (np.where(cat == 2)[0], K // 2)]
        else:
            raise ValueError(arm)
        self.subs = [(p, pmass[p], k) for p, k in subs]
        self.cat = cat
        self.stats = np.zeros(3, np.int64)

    def __call__(self, pos):
        pos = np.asarray(pos, np.int64)
        m = self.pmass[pos]; tol = m * self.ppm * 1e-6
        out = np.empty((len(pos), self.K), np.int64)
        col = 0
        for pids, masses, k in self.subs:
            lo = np.searchsorted(masses, m - tol, 'left'); hi = np.searchsorted(masses, m + tol, 'right')
            pp = np.searchsorted(pids, pos)
            present = (pp < len(pids)) & (pids[np.minimum(pp, len(pids) - 1)] == pos)
            for r in range(len(pos)):
                n = hi[r] - lo[r]
                excl = bool(present[r]) and lo[r] <= pp[r] < hi[r]
                n_eff = n - int(excl)
                if n_eff <= 0:
                    c = self.rng.integers(0, len(pids), k)
                else:
                    j = self.rng.integers(0, n_eff, k)
                    if excl:
                        j = j + (j >= (pp[r] - lo[r]))
                    c = lo[r] + j
                    if n_eff < 7:
                        h = k // 2
                        c[h:] = self.rng.integers(0, len(pids), k - h)
                c = pids[c]
                bad = c == pos[r]
                while bad.any():
                    c[bad] = pids[self.rng.integers(0, len(pids), int(bad.sum()))]; bad = c == pos[r]
                out[r, col:col + k] = c
            col += k
        self.stats += np.bincount(self.cat[out.ravel()], minlength=3)
        return out


def item_of(D, idxs):
    """Exactly the item construction of traindata.window_mrr (no augmentation)."""
    idxs = list(idxs); i = idxs[0]
    if len(idxs) == 1:
        mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]
        ce = D.ce[i]; nm = max(1, D.ce_n[i])
    else:
        mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
        ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
        nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
    pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
    return dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(D.mode[i]))


class Evaluator:
    """Frozen query sets (evalq.parquet) -> per-query and per-molecule window ranks (average ties) of the truth
    in its full-pool +-10 ppm window, plus how many decoys of each provenance x Tanimoto-to-truth bin beat it."""

    def __init__(self, D, device):
        self.D = D; self.dev = device
        self.Q = pd.read_parquet(V2 + '/evalq.parquet')
        t0 = time.time()
        self.items = [item_of(D, s) for s in self.Q.specs.values]
        self.cat = torch.as_tensor(pool_categories().astype(np.int64), device=device)
        pid = self.Q.pid.values
        m = D.pmass[pid]; tol = m * 10e-6
        self.lo = np.searchsorted(D.pmass, m - tol, 'left'); self.hi = np.searchsorted(D.pmass, m + tol, 'right')
        self.groups = self.Q.groupby('pid').indices
        print(f'[Evaluator] {len(self.Q)} queries, {len(self.groups)} windows, items {time.time()-t0:.0f}s', flush=True)

    @torch.no_grad()
    def logits(self, models, bs=128):
        models = models if isinstance(models, (list, tuple)) else [models]
        was = [mm.training for mm in models]
        for mm in models:
            mm.eval()
        Z = torch.zeros((len(self.items), self.D.nbits), dtype=torch.float32, device=self.dev)
        for s in range(0, len(self.items), bs):
            inp = fpnet.collate(self.items[s:s + bs], self.dev)
            for mm in models:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    Z[s:s + bs] += mm(*inp)[0].float()
        for mm, w in zip(models, was):
            mm.train(w)
        return Z

    @torch.no_grad()
    def run(self, models, tag=''):
        t0 = time.time()
        Z = self.logits(models)
        D = self.D; Q = self.Q; nb = D.nbits
        out_q = np.zeros((len(Q), 1 + 1 + 18), np.float64)       # rank, W, nbeat[9], ntot[9]
        mol_rows = []
        for pid, qidx in self.groups.items():
            k0 = qidx[0]; lo, hi = int(self.lo[k0]), int(self.hi[k0]); t = int(pid) - lo
            FPw = fpnet.unpack_gpu(D.PFP[lo:hi], nb)                              # (W, nb)
            cnt = FPw.sum(1); inter = FPw @ FPw[t]
            tan = inter / (cnt + cnt[t] - inter).clamp_min(1.0)
            tb = (tan >= TAN_EDGES[0]).long() + (tan >= TAN_EDGES[1]).long()
            cb = self.cat[lo:hi] * 3 + tb
            oh = torch.nn.functional.one_hot(cb, 9).float(); oh[t] = 0.0
            ntot = oh.sum(0)
            # molecule vectors: per qset, sum of the merged-query logits
            qs = Q.qset.values[qidx]; lv = Q.level.values[qidx]; sd = Q.sid.values[qidx]
            mol_keys = sorted(set((a_, int(b_)) for a_, b_, c_ in zip(qs, sd, lv) if c_ == 'merged'))
            T = lambda ix: torch.as_tensor(np.asarray(ix, np.int64), device=self.dev)
            zm = [Z[T(qidx[(qs == a_) & (sd == b_) & (lv == 'merged')])].sum(0) for a_, b_ in mol_keys]
            Zc = torch.cat([Z[T(qidx)]] + ([torch.stack(zm)] if zm else []), 0)   # (nq + nmol, nb)
            S = FPw @ Zc.T                                                          # (W, nq + nmol)
            st = S[t]
            gt = (S > st).float(); eq = (S == st).float()
            rank = 1.0 + gt.sum(0) + 0.5 * (eq.sum(0) - 1.0)
            nbeat = oh.T @ gt                                                       # (9, nq + nmol)
            rank = rank.cpu().numpy(); nbeat = nbeat.T.cpu().numpy(); ntot = ntot.cpu().numpy()
            nq = len(qidx)
            out_q[qidx, 0] = rank[:nq]; out_q[qidx, 1] = hi - lo
            out_q[qidx, 2:11] = nbeat[:nq]; out_q[qidx, 11:20] = ntot[None, :]
            for j, (a_, b_) in enumerate(mol_keys):
                sel = (qs == a_) & (sd == b_) & (lv == 'merged'); k = qidx[sel][0]
                mol_rows.append([-1, a_, 'molecule', b_, int(pid), -1, -1, int(sel.sum()), Q.npsplit.values[k],
                                 rank[nq + j], hi - lo] + list(nbeat[nq + j]) + list(ntot))
        cols_c = [f'nb_{c}_{b}' for c in CAT_NAMES for b in range(3)]
        cols_t = [f'nt_{c}_{b}' for c in CAT_NAMES for b in range(3)]
        res = Q[['q', 'qset', 'level', 'sid', 'pid', 'mode', 'lib', 'n_spec', 'npsplit']].copy()
        res['rank'] = out_q[:, 0]; res['W'] = out_q[:, 1].astype(np.int32)
        for j, c in enumerate(cols_c):
            res[c] = out_q[:, 2 + j].astype(np.int32)
        for j, c in enumerate(cols_t):
            res[c] = out_q[:, 11 + j].astype(np.int32)
        mol = pd.DataFrame(mol_rows, columns=['q', 'qset', 'level', 'sid', 'pid', 'mode', 'lib', 'n_spec', 'npsplit',
                                              'rank', 'W'] + cols_c + cols_t)
        res = pd.concat([res, mol], ignore_index=True)
        res['rr'] = np.where(res['rank'].values <= 25, 1.0 / res['rank'].values, 0.0)
        print(f'[Evaluator] {tag} done {time.time()-t0:.0f}s  ' + quick_summary(res), flush=True)
        return res


def quick_summary(res):
    s = res.groupby(['qset', 'level']).rr.mean()
    return ' '.join(f'{a}_{b}={v:.4f}' for (a, b), v in s.items())


# ---------------------------------------------------------------- weights / aggregation / bootstrap
def load_truth_g():
    return pd.read_parquet(V2 + '/truth_g.parquet')          # sid, pid, g, w_full, w_temp


def per_structure(res, g=None):
    """-> DataFrame index (set, sid) with columns single/merged/molecule (mean RR per structure) and weights.
    sets: np, np-dev, np-lock, nplib, npo."""
    if g is None:
        g = load_truth_g()
    v = res.groupby(['qset', 'sid', 'level']).rr.mean().unstack('level')
    v = v.reset_index()
    rows = [v[v.qset == 'nplib'].assign(set='nplib'), v[v.qset == 'npo'].assign(set='npo'),
            v[v.qset == 'np'].assign(set='np')]
    sp = pd.read_parquet(V2 + '/np_split.parquet')[['sid', 'split']]
    npv = v[v.qset == 'np'].merge(sp, on='sid')
    rows += [npv[npv.split == 'dev'].drop(columns='split').assign(set='np-dev'),
             npv[npv.split == 'lock'].drop(columns='split').assign(set='np-lock')]
    out = pd.concat(rows, ignore_index=True).drop(columns='qset')
    out = out.merge(g[['sid', 'g', 'w_full', 'w_temp']], on='sid', how='left')
    assert out.g.notna().all()
    return out


LEVELS = ('single', 'merged', 'molecule')
WEIGHTS = ('unw', 'w_temp', 'w_full')


def wmean(x, w):
    return float((x * w).sum() / w.sum())


def metrics(ps, sets=('nplib', 'np-dev', 'np-lock', 'np', 'npo')):
    rows = []
    for s in sets:
        d = ps[ps.set == s]
        for lv in LEVELS:
            for wn in WEIGHTS:
                w = np.ones(len(d)) if wn == 'unw' else d[wn].values
                rows.append(dict(set=s, level=lv, weight=wn, n=len(d), ess=w.sum() ** 2 / (w ** 2).sum(),
                                 mrr=wmean(d[lv].values, w)))
    return pd.DataFrame(rows)


def paired_boot(psA, psB, sets=('nplib', 'np-dev', 'np-lock', 'np', 'npo'), n=2000, seed=1):
    """B - A per structure; resample structures with replacement (weights travel with the structure)."""
    rows = []
    for s in sets:
        a = psA[psA.set == s].set_index('sid').sort_index(); b = psB[psB.set == s].set_index('sid').sort_index()
        assert (a.index == b.index).all()
        r = np.random.default_rng(seed); ns = len(a)
        picks = r.integers(0, ns, (n, ns))
        cnts = np.stack([np.bincount(p, minlength=ns) for p in picks])            # (n, ns)
        for lv in LEVELS:
            dlt = b[lv].values - a[lv].values
            for wn in WEIGHTS:
                w = np.ones(ns) if wn == 'unw' else a[wn].values
                cw = cnts * w[None, :]
                bs = (cw * dlt[None, :]).sum(1) / cw.sum(1)
                rows.append(dict(set=s, level=lv, weight=wn, diff=wmean(dlt, w), lo90=float(np.quantile(bs, 0.05)),
                                 hi90=float(np.quantile(bs, 0.95)), ess=w.sum() ** 2 / (w ** 2).sum()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- importance-weighted positives (variant, off by default)
class IWSampler:
    """Replacement for Data.sample_ids: same half spectrum-level / half (sid, mode)-group-level design, but structures
    are drawn with probability proportional to w = exp(tau * min(g, cap)) (g = density ratio toward COCONUT-only).
    Sampling with replacement via cdf lookup (duplicates within a batch are negligible)."""

    def __init__(self, D, tau, cap=4.117):
        G = np.load(V2 + '/pool_g.npy').astype(np.float64)
        self.D = D
        ws = np.exp(tau * np.minimum(G[D.sid2pid[D.sid[D.tr]]], cap))
        self.cdf_s = np.cumsum(ws); self.cdf_s /= self.cdf_s[-1]
        gfirst = D.grp_order[D.gs[D.tr_groups]]                      # a spectrum of each train group
        wg = np.exp(tau * np.minimum(G[D.sid2pid[D.sid[gfirst]]], cap))
        self.cdf_g = np.cumsum(wg); self.cdf_g /= self.cdf_g[-1]
        self.ess_s = ws.sum() ** 2 / (ws ** 2).sum() / len(ws); self.ess_g = wg.sum() ** 2 / (wg ** 2).sum() / len(wg)

    def __call__(self, B):
        D = self.D; h = B // 2
        a = D.tr[np.minimum(np.searchsorted(self.cdf_s, D.rng.random(h)), len(self.cdf_s) - 1)]
        gs = D.tr_groups[np.minimum(np.searchsorted(self.cdf_g, D.rng.random(B - h)), len(self.cdf_g) - 1)]
        b = np.array([D.rng.choice(D.grp_order[D.gs[g]:D.ge[g]]) for g in gs])
        return np.concatenate([a, b])
