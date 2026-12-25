"""PROP-046 g-B の追加 (10-12 司令、記述統計・判定なし): [M+H]+ の無い分子で、engine 2 の FPNet (prvsiyan、adduct の埋め込みあり) と
自前 F100 の予測が Ahmed の FPNet A+B (攻めの PubChem runner) より当たるかを、同じ PubChem 窓の中の正解の順位と bit AUC で比べる。CPU のみ。

標本 = p046_gB の 201 分子 + 負イオンだけの 19 分子 (同じ層)。窓 = Ahmed の索引 (casmi26-p026-pctier) の ±10 ppm (中心は gB と同じ target)。
モデル (6,930 bit = prvsiyan の bit 定義、`casmi.channels.pubfp`):
  eng2 = casmi26-fp-models-v2 の fp_single_s2 + fp_merged_m1 (攻め・保守の engine 2 と同じ重み)
  f100 = 自前 fp_{single,merged}_all_s7 と _s17 の 2 対の平均 (PROP-020 の F100×2)
  分子の logits = spectrum ごとの pair_logits の平均。点 = Bernoulli の対数尤度 (ll) と内積 (dot) の 2 通り
数える量: 正解の FP の点を窓の全候補と比べた順位 (1 + 点が上の候補数)・上位 25 か・bit AUC。Ahmed の値は p046_gB の orig (fz_rank_full・bit_auc) を並べる
出力: experiments/evidence/p046-gB/fp_compare.parquet・fp_compare.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=14 scripts/run_limited.sh --cores 14 .venv_gpu/bin/python scripts/p046_gB2.py
"""
import json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.channels import pubfp  # noqa: E402

A = os.path.join(ROOT, 'data/processed/kaggle_assets')
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
ENG2 = [os.path.join(A, 'casmi26-p026-b420-assets/casmi26-fp-models-v2', f) for f in ('fp_single_s2.pt', 'fp_merged_m1.pt')]
F100 = [[os.path.join(ROOT, 'data/processed/p008/fpnet', f'fp_{v}_all_s{s}.pt') for v in ('single', 'merged')] for s in (7, 17)]
BITS = os.path.join(ROOT, 'data/processed/p008/public/coco/fp_bits.npy')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
EV = os.path.join(ROOT, 'experiments/evidence/p046-gB')
PPM = 10.0
_W = {}


def init():
    _W['mass'] = np.load(os.path.join(PCDIR, 'pc_mass.npy'), mmap_mode='r')
    _W['off'] = np.load(os.path.join(PCDIR, 'pc_off.npy'), mmap_mode='r')
    _W['buf'] = np.load(os.path.join(PCDIR, 'pc_smiles.npy'), mmap_mode='r')
    _W['bits'] = np.load(BITS)


def window(target):
    tol = target * PPM * 1e-6
    a = int(np.searchsorted(_W['mass'], target - tol, 'left')); b = int(np.searchsorted(_W['mass'], target + tol, 'right'))
    if b <= a:
        return []
    off = np.asarray(_W['off'][a:b + 1]).astype(np.int64)
    raw = bytes(_W['buf'][off[0]:off[-1]])
    return [raw[off[i] - off[0]:off[i + 1] - off[0]].decode('ascii') for i in range(b - a)]


def _auc(score, y):
    y = y.astype(bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().values
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def work(task):
    mid, target, tsmi, zs = task
    bits = _W['bits']
    smis = window(float(target))
    F = []
    for s in smis:
        f = pubfp._fp_one(s)
        if f is not None:
            F.append(f[bits])
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    tf = pubfp._fp_one(tsmi)[bits].astype(np.float32)
    out = dict(molecule_id=mid, n_window=len(smis), n_fp=len(F))
    for name, z in zs.items():
        z = z.astype(np.float32)
        lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)          # log σ(z), log σ(−z)
        ll = F @ (lp - ln) + ln.sum(); tll = float(tf @ (lp - ln) + ln.sum())
        dot = F @ z; tdot = float(tf @ z)
        out[f'{name}_ll_rank'] = int(1 + (ll > tll).sum())
        out[f'{name}_dot_rank'] = int(1 + (dot > tdot).sum())
        out[f'{name}_bit_auc'] = _auc(z, tf)
    return out


def main():
    t0 = time.time()
    import torch
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    gb = pd.concat([pd.read_parquet(os.path.join(EV, 'per_molecule.parquet')),
                    pd.read_parquet(os.path.join(EV, 'neg', 'per_molecule.parquet'))])
    gb = gb[gb.variant == 'orig'].drop_duplicates('molecule_id').set_index('molecule_id')
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet')) for p in ('e180_400', 'e180_rest1172')])
    te = te[te.molecule_id.isin(gb.index)]
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in ('e180_400', 'e180_rest1172')]).set_index('molecule_id')
    mids = sorted(gb.index)
    groups = [te[te.molecule_id == m].head(16).reset_index(drop=True) for m in mids]
    Z = {}
    for name, pairs in (('eng2', [ENG2]), ('f100', F100)):
        acc = None
        for sp, mp in pairs:
            nets = pubfp.load_pair(sp, mp, device='cpu')
            lg, st = pubfp.pair_logits(groups, nets, device='cpu')
            offs = np.cumsum([0] + [len(g) for g in groups])
            mol = np.stack([lg[offs[i]:offs[i + 1]].mean(0) for i in range(len(groups))])
            acc = mol if acc is None else acc + mol
            print(f'[p046 gB2] {name} {os.path.basename(sp)} {st} {time.time()-t0:.0f}s', flush=True)
        Z[name] = acc / len(pairs)
        assert np.isfinite(Z[name]).all() and (np.abs(Z[name]).sum(1) > 0).all(), f'{name}: logits が 0 / NaN の分子がある'
    tasks = [(m, float(gb.at[m, 'target']), truth.at[m, 'smiles'], {n: Z[n][i] for n in Z}) for i, m in enumerate(mids)]
    rows = []
    with get_context('fork').Pool(workers, initializer=init) as P:
        for k, r in enumerate(P.imap_unordered(work, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 20 == 0:
                print(f'  {k+1}/{len(tasks)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).set_index('molecule_id')
    df['group'] = gb.group.reindex(df.index).replace({'other': 'neg'})
    df['ahmed_rank'] = gb.fz_rank_full.reindex(df.index); df['ahmed_bit_auc'] = gb.bit_auc.reindex(df.index)
    df['ahmed_list_pos'] = gb.list_pos.reindex(df.index)
    df.reset_index().to_parquet(os.path.join(EV, 'fp_compare.parquet'), index=False)
    S = {}
    for g, s in df.groupby('group'):
        d = dict(n=len(s))
        for m in ('ahmed', 'eng2_ll', 'eng2_dot', 'f100_ll', 'f100_dot'):
            col = 'ahmed_rank' if m == 'ahmed' else f'{m}_rank'
            d[m] = dict(top25=round(float((s[col] <= 25).mean()), 3), top100=round(float((s[col] <= 100).mean()), 3),
                        rank_med=float(s[col].median()), pct_med=round(float((s[col] / s.n_window).median()), 4))
        for m in ('ahmed', 'eng2', 'f100'):
            d[f'{m}_bit_auc_med'] = round(float(s[f'{m}_bit_auc'].median()), 4)
        S[g] = d
    json.dump(dict(summary=S, secs=round(time.time() - t0)), open(os.path.join(EV, 'fp_compare.json'), 'w'), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))
    print('[p046 gB2] DONE', flush=True)


if __name__ == '__main__':
    main()
