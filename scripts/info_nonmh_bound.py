#!/usr/bin/env python3
"""info 調査 (PROP なし、ledger info-nonmh-bound): 原因 C (非 MH の損) の上限を test 型 (np-examples = J-np 250) で引き直す。CPU のみ。

物差しは PROP-048 と同じ (`scripts/p048_np.py` の work を流用): F100 (自前 FPNet 2 対の平均) の molecule logits z と、
pctier の正解 exact mass ±10 ppm の窓の全候補の Bernoulli 対数尤度 ll で、正解の順位 (上位 25 か)。
spectrum の抽出 (分子ごと、np-examples の行から、行番号の昇順で並べ直して z を作る):
  all16      p048 と同じ先頭 16 本 (identity: p048 の f100_all_ll_rank と分子ごとに一致を assert)
  thin_s     各行を確率 p で残す (分子に最低 1 本)、p は抽出後の平均が 3.75 本/分子になる値 (主、seed 0-9)
  pois_s     k = 1 + Poisson(λ) を分子の行数で頭打ち、平均 3.75 になる λ (副、seed 0-9)
  mh_s       thin_s で MH が抜けた分子のうち np-examples に MH 行がある分子: 同じ本数を MH 行から (反実仮想 = 「MH 並み」の paired)
層: 抽出の adduct で MH あり / 正イオン非 MH (posnon) / 負イオンだけ (neg)。
出力: data/processed/info-preproc/nonmh_per_mol.parquet (分子 × 抽出、git 外)、experiments/evidence/info-preproc/nonmh_summary.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_gpu/bin/python scripts/info_nonmh_bound.py
"""
import json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402
import p048_np as P  # noqa: E402
from casmi.channels import pubfp  # noqa: E402

DATA = '/path/to/enveda/data'
SPLIT = os.path.join(DATA, 'processed/splits/split_v2')
OUTD = os.path.join(DATA, 'processed/info-preproc')
EV = os.path.join(ROOT, 'experiments/evidence/info-preproc')
SEEDS = list(range(10))
TARGET_MEAN = 3.75
POSN = P.POSN


def layer(adds):
    s = set(adds)
    if '[M+H]+' in s:
        return 'MH'
    if all(a.endswith('-') for a in s):
        return 'neg'
    return 'posnon'


def sub_of(adds):
    """MH 無しの分子の内訳 (p048 の group_of と同じ優先順: H2O > NH4 > Na > K、負イオンだけ = neg)。"""
    return P.group_of(adds)


def exp_thin(n, p):
    # E[max(1, Bin(n,p))] = n p + P(Bin = 0)
    return float(np.mean(n * p + (1 - p) ** n))


def solve(f, lo, hi):
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < TARGET_MEAN else (lo, mid)
    return (lo + hi) / 2


def exp_pois(n, lam, rng=np.random.default_rng(12345), m=4000):
    k = 1 + rng.poisson(lam, size=(m, len(n)))
    return float(np.minimum(k, n).mean())


def main():
    t0 = time.time()
    import torch
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    J = pan[pan.panel == 'J-np'].set_index('group_id')
    assert len(J) == 250
    meta = pd.read_parquet(os.path.join(DATA, 'processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct'])
    rows = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    a = meta[meta.ingest_lib == 'enveda-np-examples'].merge(rows, on='row')
    a = a[a.group_id.isin(J.index)].sort_values('row')
    assert a.group_id.nunique() == 250 and len(a) == 1184, (a.group_id.nunique(), len(a))
    by = {g: s for g, s in a.groupby('group_id')}
    gids = sorted(by)
    n = np.array([len(by[g]) for g in gids])
    p_thin = solve(lambda p: exp_thin(n, p), 0.0, 1.0)
    lam = solve(lambda l: exp_pois(n, l), 0.0, 30.0)
    print(f'[nonmh] 行 {len(a)} / 250 分子 (平均 {n.mean():.2f})、thin p={p_thin:.4f}、pois λ={lam:.3f}', flush=True)
    # 抽出
    samples = {}   # (gid, variant) -> rows
    for g in gids:
        samples[(g, 'all16')] = by[g].row.head(16).tolist()
    for sd in SEEDS:
        rng = np.random.default_rng(1000 + sd)
        for g in gids:
            r = by[g].row.to_numpy()
            keep = r[rng.random(len(r)) < p_thin]
            if len(keep) == 0:
                keep = r[[rng.integers(len(r))]]
            samples[(g, f'thin_{sd}')] = sorted(keep.tolist())[:16]
        rng = np.random.default_rng(2000 + sd)
        for g in gids:
            r = by[g].row.to_numpy()
            k = min(len(r), 1 + rng.poisson(lam), 16)
            samples[(g, f'pois_{sd}')] = sorted(rng.choice(r, k, replace=False).tolist())
    # 反実仮想: thin で MH が抜けた分子に、同じ本数の MH 行
    add_of = a.set_index('row').adduct
    for sd in SEEDS:
        rng = np.random.default_rng(3000 + sd)
        for g in gids:
            rs = samples[(g, f'thin_{sd}')]
            if '[M+H]+' in set(add_of.loc[rs]):
                continue
            mh = by[g][by[g].adduct == '[M+H]+'].row.to_numpy()
            if len(mh):
                k = min(len(rs), len(mh))
                samples[(g, f'mh_{sd}')] = sorted(rng.choice(mh, k, replace=False).tolist())
    need = sorted({r for v in samples.values() for r in v})
    T = P.read_train_rows(np.asarray(need))
    keys = list(samples)
    groups = [T.loc[samples[k], P.COLS].reset_index(drop=True) for k in keys]
    print(f'[nonmh] group {len(groups)} spectrum {sum(len(x) for x in groups)} {time.time()-t0:.0f}s', flush=True)
    # z (F100 の 2 対の平均、p048.molecule_z と同じ)
    offs = np.cumsum([0] + [len(x) for x in groups])
    acc = None; stats = []
    for sp, mp in g2.F100:
        nets = pubfp.load_pair(sp, mp, device='cpu')
        lg, st = pubfp.pair_logits(groups, nets, device='cpu')
        stats.append(st)
        mol = np.stack([lg[offs[i]:offs[i + 1]].mean(0) for i in range(len(groups))])
        acc = mol if acc is None else acc + mol
    Z = acc / len(g2.F100)
    bad = ~(np.isfinite(Z).all(1) & (np.abs(Z).sum(1) > 0))
    assert not bad.any(), f'logits が 0 / NaN: {[keys[i] for i in np.where(bad)[0][:10]]}'
    print(f'[nonmh] logits {stats} {time.time()-t0:.0f}s', flush=True)
    zof = {}
    for i, (g, v) in enumerate(keys):
        zof.setdefault(g, {})[v] = Z[i]
    jobs = []
    for i, g in enumerate(gids):
        tsmi = J.at[g, 'truth_smiles']
        target, _ = P.exact_mass(tsmi)
        jobs.append((g, target, tsmi, zof[g]))
    out = []
    with get_context('fork').Pool(workers, initializer=g2.init) as Pl:
        for r in Pl.imap_unordered(P.work, jobs, chunksize=1):
            out.append(r)
    print(f'[nonmh] ranks {len(out)} {time.time()-t0:.0f}s', flush=True)
    recs = []
    for r in out:
        g = r['k']
        for v in zof[g]:
            rs = samples[(g, v)]
            adds = add_of.loc[rs].tolist()
            recs.append(dict(group_id=g, molecule_id=J.at[g, 'molecule_id'], variant=v, n_spec=len(rs), layer=layer(adds),
                             sub=sub_of(adds), adducts=';'.join(adds), n_window=r['n_window'], ll_rank=r[f'{v}_ll_rank'],
                             bit_auc=r[f'{v}_bit_auc'], mono_mass=float(J.at[g, 'mono_mass']),
                             lib_has_mh=bool((by[g].adduct == '[M+H]+').any())))
    df = pd.DataFrame(recs)
    df['top25'] = df.ll_rank <= 25
    df.to_parquet(os.path.join(OUTD, 'nonmh_per_mol.parquet'), index=False)
    # identity: all16 の順位 = p048 の f100_all_ll_rank
    pr = pd.read_parquet(os.path.join(DATA, 'processed/p048/ranks.parquet'))
    pt = pd.read_parquet(os.path.join(DATA, 'processed/p048/tasks_meta.parquet'))
    ref = pt.merge(pr, on='k'); ref = ref[ref.panel == 'J-np'].set_index('molecule_id').f100_all_ll_rank
    mine = df[df.variant == 'all16'].set_index('molecule_id').ll_rank
    match = float((mine.reindex(ref.index) == ref).mean())
    print(f'[nonmh] identity all16 vs p048: 一致 {match:.4f}', flush=True)
    assert match >= 0.95, match
    json.dump(dict(p_thin=p_thin, lam=lam, identity_match=match, logits_stats=stats, secs=round(time.time() - t0)),
              open(os.path.join(EV, 'nonmh_run_meta.json'), 'w'), indent=1, default=str)
    print('[nonmh] DONE', flush=True)


if __name__ == '__main__':
    main()
