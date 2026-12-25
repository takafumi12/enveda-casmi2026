"""PROP-049 D1 (記述、判定なし): 攻めの Ahmed PubChem channel (b421 の runner = probe_core2、K = 25、FPNet A+B) で、
z を選んだ spectrum だけで作ったときの fz_top・S・rel のずれと、判断 (枠の型・昇格) の反転、list の入れ替わりを正解なしで数える。CPU のみ。

対象 (露出分子 = MH があり、外す spectrum がある): E180 (e180_400・e180_rest1172) と MB116 (主、Ahmed の FPNet の学習外)、
  J-np・J-c1 (副、Ahmed の FPNet は np-examples を学習 = in-sample)。spectrum は runner と同じ並び・先頭 16 本。
変種: base (全 spectrum) / apos (posnon を外す) / amh (MH だけ)。窓の中心は全 spectrum の中性質量の中央値のまま。
判断 (cell 17、A+p4): 強い枠 = rel > 600、昇格 = (S > 6 かつ top_pop >= 5) or rel > 250。rel = fz_top − pool 窓の最大 f·z。
数える量: (a) fz_top・S・rel の差の分布 (b) 判断も X の z にしたときの反転 (c) 事前固定の形 (判断は base) での PubChem の
  1 位・上位 5 の入れ替わり。
出力: experiments/evidence/p049-d1/{per_molecule.parquet, d1.json}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p049_d1.py
"""
import glob, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
V3MOD = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models')
POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
POPDIR = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
K25 = os.path.join(ROOT, 'data/processed/p044/g0/k25')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
OUT = os.path.join(ROOT, 'experiments/evidence/p049-d1')
REL_TH, S_TAU, POP_TAU, P4_REL = 600.0, 6.0, 5.0, 250.0
MH = '[M+H]+'
os.environ.setdefault('CASMI_POP_DIR', POPDIR)
os.environ.setdefault('CASMI_POP_LAM', '0.25')
os.environ.setdefault('CASMI_POP_UNION', '200')
sys.path.insert(0, V3CODE)
sys.path.insert(0, K25)
COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'collision_energy_ev', 'ionization_mode']


def keep(adducts, arm):
    a = np.asarray(adducts)
    if MH not in set(a) or arm == 'base':
        return np.ones(len(a), bool)
    if arm == 'amh':
        return a == MH
    return (a == MH) | np.char.endswith(a.astype(str), '-')


def spectra_of(sub):
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                        ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out


def load_sets():
    rows = []
    for p in ['e180_400', 'e180_rest1172', 'mb116']:
        t = pd.read_parquet(os.path.join(PAN, p, 'test.parquet'))
        t['panel'] = 'MB116' if p == 'mb116' else 'E180'
        rows.append(t)
    ext = pd.concat(rows, ignore_index=True)
    ext['mid'] = ext['panel'] + ':' + ext['molecule_id'].astype(str)
    sel = pd.read_parquet(os.path.join(ROOT, 'data/processed/p049/sel_t0.parquet'))
    sel = sel[sel['set'].isin(['J-np', 'J-c1'])].sort_values('qs_pos')
    urows = np.unique(sel['row'].to_numpy())
    tr = pq.read_table(os.path.join(ROOT, 'data/raw/train.parquet'), columns=COLS).take(urows).to_pandas()
    tr.index = urows
    j = tr.loc[sel['row'].to_numpy()].reset_index(drop=True)
    j['panel'] = sel['set'].to_numpy()
    j['mid'] = sel['qid'].to_numpy()
    return pd.concat([ext[['mid', 'panel'] + COLS], j[['mid', 'panel'] + COLS]], ignore_index=True)


def decide(d):
    rel = d['fz_top'] - d['best_pool_fz'] if (d['fz_top'] is not None and np.isfinite(d['best_pool_fz'])) else np.inf
    return dict(rel=rel, agg=bool(rel > REL_TH), promo=bool((d['S'] > S_TAU and d['top_pop'] >= POP_TAU) or rel > P4_REL))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    import torch
    import probe_core2 as pc
    from casmi import fpnet, chem
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    df = load_sets()
    df['nm'] = chem.neutral_mass(df.precursor_mz.values.astype(np.float64), df.adduct.values)
    bank = fpnet.ModelBank(sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt'))), device='cpu')
    bits = np.load(os.path.join(POOL, 'fp_bits.npy')); nbits = len(bits)
    pmass = pd.read_parquet(os.path.join(POOL, 'pool_meta.parquet'), columns=['mass']).mass.values.astype(np.float64)
    pfp = np.load(os.path.join(POOL, 'pool_fp.npy'), mmap_mode='r')
    tasks, meta = [], []
    for mid, sub in df.groupby('mid', sort=True):
        ad = sub.adduct.astype(str).to_numpy()
        if MH not in set(ad) or (ad == MH).all():
            continue
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        target = float(np.median(nms))
        tol = target * 10e-6
        a, b = np.searchsorted(pmass, target - tol, 'left'), np.searchsorted(pmass, target + tol, 'right')
        if b <= a:
            tol = target * 30e-6
            a, b = np.searchsorted(pmass, target - tol, 'left'), np.searchsorted(pmass, target + tol, 'right')
        F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64) if b > a else None
        layer = 'posnon' if any(x.endswith('+') and x != MH for x in ad) else 'neg_only'
        done = {}
        for arm in ('base', 'apos', 'amh'):
            k = keep(ad, arm)
            sig = tuple(np.where(k)[0][:16])
            if sig in done:                       # apos が base と同じ (neg だけの分子) なら計算を共有
                meta.append(dict(mid=mid, arm=arm, same_as=done[sig]))
                continue
            z = pc.molecule_logits(bank, spectra_of(sub[k])[:16])
            assert z is not None and np.isfinite(z).all(), (mid, arm)
            best = float((F @ z.astype(np.float64)).max()) if F is not None else float('nan')
            done[sig] = arm
            tasks.append((f'{mid}|{arm}', target, z))
            meta.append(dict(mid=mid, arm=arm, same_as=None, best_pool_fz=best, panel=sub.panel.iloc[0], layer=layer,
                             n_spec=len(sub), n_kept=int(k.sum()), zabs=float(np.abs(z).mean())))
    del bank
    print(f'[p049 d1] logits {len(tasks)} tasks {time.time() - t0:.0f}s', flush=True)
    res = {}
    with get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8')), initializer=pc.init_worker,
                                  initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
        for k, (tid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):
            res[tid] = dict(keys=keys, fz_top=d.get('fz_top'), S=d.get('S', 0.0), top_pop=d.get('top_pop', 0.0))
            if (k + 1) % 25 == 0:
                print(f'  {k + 1}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    m = pd.DataFrame(meta)
    first = m[m.same_as.isna()].set_index(['mid', 'arm'])
    rows = []
    for mid, g in m.groupby('mid'):
        info = first.loc[(mid, 'base')]
        out = dict(mid=mid, panel=info['panel'], layer=info['layer'], n_spec=info['n_spec'])
        rb = res[f'{mid}|base']; db = decide({**rb, 'best_pool_fz': info['best_pool_fz']})
        out.update(base_fz_top=rb['fz_top'], base_S=rb['S'], base_rel=db['rel'], base_agg=db['agg'], base_promo=db['promo'],
                   base_zabs=info['zabs'], base_top1=(rb['keys'][:1] or [None])[0])
        for arm in ('apos', 'amh'):
            r = g[g.arm == arm].iloc[0]
            src = arm if pd.isna(r.same_as) else r.same_as
            rx = res[f'{mid}|{src}']; fi = first.loc[(mid, src)]
            dx = decide({**rx, 'best_pool_fz': fi['best_pool_fz']})
            out.update({f'{arm}_exposed': src != 'base', f'{arm}_fz_top': rx['fz_top'], f'{arm}_S': rx['S'], f'{arm}_rel': dx['rel'],
                        f'{arm}_zabs': fi['zabs'], f'{arm}_agg_flip': dx['agg'] != db['agg'], f'{arm}_promo_flip': dx['promo'] != db['promo'],
                        f'{arm}_promo': dx['promo'], f'{arm}_top1_change': (rx['keys'][:1] or [None])[0] != out['base_top1'],
                        f'{arm}_top5_overlap': len(set(rx['keys'][:5]) & set(rb['keys'][:5]))})
        rows.append(out)
    pm = pd.DataFrame(rows)
    pm.to_parquet(os.path.join(OUT, 'per_molecule.parquet'), index=False)
    rep = {'secs': round(time.time() - t0)}
    for arm in ('apos', 'amh'):
        for grp, gg in pm.groupby(pm.panel.isin(['E180', 'MB116']).map({True: 'external', False: 'J_insample'})):
            x = gg[gg[f'{arm}_exposed']]
            if not len(x):
                continue
            rep[f'{arm}_{grp}'] = dict(
                n=int(len(x)), panels=x.panel.value_counts().to_dict(),
                d_fz_top_median=float((x[f'{arm}_fz_top'] - x.base_fz_top).median()),
                d_S_median=float((x[f'{arm}_S'] - x.base_S).median()),
                d_rel_median=float((x[f'{arm}_rel'] - x.base_rel).replace([np.inf, -np.inf], np.nan).median()),
                zabs_ratio_median=float((x[f'{arm}_zabs'] / x.base_zabs).median()),
                agg_flip=int(x[f'{arm}_agg_flip'].sum()), promo_flip=int(x[f'{arm}_promo_flip'].sum()),
                promo_base=int(x.base_promo.sum()), promo_arm=int(x[f'{arm}_promo'].sum()),
                flip_frac=float((x[f'{arm}_agg_flip'] | x[f'{arm}_promo_flip']).mean()),
                top1_change=int(x[f'{arm}_top1_change'].sum()), top5_overlap_mean=float(x[f'{arm}_top5_overlap'].mean()))
    json.dump(rep, open(os.path.join(OUT, 'd1.json'), 'w'), indent=1, default=str)
    print('[p049 d1] DONE', json.dumps(rep, default=str), flush=True)


if __name__ == '__main__':
    main()
