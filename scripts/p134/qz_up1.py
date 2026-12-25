"""PROP-134 段 2 (b): Q_up1 (p134/q_up1 の 2 seed × single/merged) の分子ごとの z を、H・EV1・守りの問いに出す (GPU 1 枚)。

作りは p096_qlogits・p116_mm2z と同じ: 1 seed の z = single と merged の対の `pubfp.pair_logits` を分子の先頭 16 行で平均、256 分子ずつ。
2 seed の平均は p117_feat (J・H の lane) と v5 の pc_runner (lane の p096_qz.npz) が使う形。
identity (値を出す前に): (i) 今の Q (all_q) の H の z が保存済みの p096/qz/h_q_s{7,17}.npz と一致 (max |Δz| ≤ 1e-3 × 尺度)
  (ii) qfull (NB の Q) の e180_400 の 2 seed 平均が v5 の run の working/p096_qz.npz と一致 (p116_mm2z と同じ確かめ)。
  重みの sha は up1_outputs.json と照合
組 (問いの元):
  h            p096/panels/h/test.parquet
  ev1          p134/panels/ev1/test.parquet (scripts/p134/ev1_panel.py)
  mm2a_0〜2    p111/judge/comp/<lane>/test.parquet
  mb32・e180_400  p112/runs/9c/<lane>/kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet (v5 の run の問い)
  e180_rest1172  p033/panels/e180_rest1172/test.parquet (E180 を 1,572 全部にするときの残り、§4 の見積もりの要確認)
出力: data/processed/p134/qz/<set>_q_up1_s{7,17}.npz (molecule_id・z、p096/qz の形) と <set>_up1.npz (2 seed の平均、p116/mm2z の形)。
  集計 experiments/evidence/p134-feat/qz_up1.json
assert: 分子の 99% 超で z が全ゼロでない・有限 / molecule_id が問いの分子と一致
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p134/qz_up1.py
PROP-140 (段 1): --q-dir p140/q_ps_up1 --q-tag q_ps_up1 --q-sha experiments/evidence/p140-s1/q_ps_outputs.json --out data/processed/p140/qz_s1
  --ev experiments/evidence/p140-s1 で Q_ps up1 の z を別の出力へ (<set>_q_ps_up1_s{7,17}.npz と 2 seed 平均 <set>_ps_up1.npz)。
  このとき identity に (iii) Q_up1 を同じ口で通すと p134/qz/h_q_up1_s{7,17}.npz と一致、を足す
PROP-133 (段 0): --sets hx --out data/processed/p133/qz --ev experiments/evidence/p133-s0 で HOLDX の試す問い (p133/hx/panel) だけを
  別の出力へ (identity は同じく先に通す。p134 の qz と evidence は上書きしない)
"""
import argparse, hashlib, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.channels import pubfp  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p134/qz'); EV = os.path.join(ROOT, 'experiments/evidence/p134-feat')
UP = os.path.join(ROOT, 'experiments/evidence/p134-up/up1_outputs.json')
NB = 10226
RUN = os.path.join(PR, 'p112/runs/9c')
QFULL = os.path.join(PR, 'kaggle_assets/casmi26-p103-own')
OLD = os.path.join(PR, 'p096/fpnet')
V5T = 'kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'
SETS = {'h': 'p096/panels/h/test.parquet', 'ev1': 'p134/panels/ev1/test.parquet',
        'mm2a_0': 'p111/judge/comp/mm2a_0/test.parquet', 'mm2a_1': 'p111/judge/comp/mm2a_1/test.parquet',
        'mm2a_2': 'p111/judge/comp/mm2a_2/test.parquet', 'mb32': f'p112/runs/9c/mb32/{V5T}',
        'e180_400': f'p112/runs/9c/e180_400/{V5T}', 'e180_rest1172': 'p033/panels/e180_rest1172/test.parquet',
        'hx': 'p133/hx/panel/test.parquet',   # PROP-133 (--sets hx だけ)
        'hx_add': 'p133/hx2/panel_add/test.parquet',
        'rm': os.environ.get('P147_RM_ROOT', 'p147/rm') + '/panel/test.parquet'}   # PROP-147 段 3 の R_m の模擬の群 (--sets rm だけ、--out は p147/rm/qz)   # PROP-133 の単位の選び直しで足す問い (scripts/p133/y_resel.py)


def log(*a):
    print('[p134 qz]', time.strftime('%H:%M:%S'), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def per_seed(te, nets):
    """分子ごと (te の初出順) の z (1 seed)。p096_qlogits と同じ"""
    groups, mids = [], []
    for mid, sub in te.groupby('molecule_id', sort=False):
        groups.append(sub.iloc[:16].reset_index(drop=True)); mids.append(str(mid))
    Z = np.zeros((len(groups), NB), np.float32)
    for s in range(0, len(groups), 256):
        g = groups[s:s + 256]
        out, _ = pubfp.pair_logits(g, nets, device='cuda', nbits=NB)
        off = np.cumsum([0] + [len(x) for x in g])
        for i in range(len(g)):
            Z[s + i] = out[off[i]:off[i + 1]].mean(0)
    return np.asarray(mids), Z


def load(single, merged):
    return pubfp.load_pair(single, merged, device='cuda', nbits=NB)


def main():
    global OUT, EV
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default='', help='既定 = hx 以外の全部 (PROP-134)')
    ap.add_argument('--out', default='')
    ap.add_argument('--ev', default='')
    ap.add_argument('--q-dir', default='p134/q_up1', help='PROP-140: ckpt の dir (data/processed から)')
    ap.add_argument('--q-tag', default='q_up1', help='PROP-140: ckpt の tag (fp_<view>_all_<tag>_s<seed>_last.pt)')
    ap.add_argument('--q-sha', default=UP, help='PROP-140: ckpt の sha の json')
    args = ap.parse_args()
    alt_q = args.q_tag != 'q_up1'
    if alt_q:
        assert args.out and args.ev and os.path.realpath(args.out) != os.path.realpath(OUT), '--q-tag を替えるときは別の --out・--ev へ'
    sets = args.sets.split(',') if args.sets else [k for k in SETS if k not in ('hx', 'hx_add', 'rm')]
    assert set(sets) <= set(SETS), sets
    if args.sets:
        assert args.out and args.ev and os.path.realpath(args.out) != os.path.realpath(OUT), '--sets のときは別の --out・--ev へ'
    if 'rm' in sets:                                      # PROP-147: rm は p147/rm の下だけに書く
        assert sets == ['rm'] and os.path.realpath(args.out).startswith(os.path.realpath(os.path.join(PR, 'p147/rm')) + '/'), args.out
    if args.out:
        OUT = args.out
    if args.ev:
        EV = args.ev
    import torch
    assert torch.cuda.is_available()
    t0 = time.time()
    rep = dict(identity={}, sets={})
    # (i) all_q の H
    te = pd.read_parquet(os.path.join(PR, SETS['h']))
    for s in (7, 17):
        m, Z = per_seed(te, load(os.path.join(OLD, f'fp_single_all_q_s{s}_last.pt'), os.path.join(OLD, f'fp_merged_all_q_s{s}_last.pt')))
        ref = np.load(os.path.join(PR, f'p096/qz/h_q_s{s}.npz'))
        assert (ref['molecule_id'].astype(str) == m).all()
        d = float(np.abs(ref['z'] - Z).max()); sc = float(np.median(np.abs(ref['z']).max(1)))
        rep['identity'][f'h_all_q_s{s}'] = dict(maxabs=d, scale=sc)
        assert d <= 1e-3 * sc, rep['identity']
    # (ii) qfull の e180_400 (lane の 2 seed 平均)
    te = pd.read_parquet(os.path.join(PR, SETS['e180_400']))
    zz = []
    for s in (7, 17):
        m, Z = per_seed(te, load(os.path.join(QFULL, f'fp_single_all_qfull_s{s}_last.pt'), os.path.join(QFULL, f'fp_merged_all_qfull_s{s}_last.pt')))
        zz.append(Z)
    ref = np.load(os.path.join(RUN, 'e180_400/kroot/kaggle/working/p096_qz.npz'))
    rz = dict(zip(ref['molecule_id'].astype(str), ref['z']))
    A = 0.5 * (zz[0] + zz[1])
    d = float(max(np.abs(rz[x] - A[i]).max() for i, x in enumerate(m))); sc = float(np.median(np.abs(ref['z']).max(1)))
    rep['identity']['e180_400_qfull_mean'] = dict(maxabs=d, scale=sc, n=len(m))
    assert set(rz) == set(m) and d < 1e-3 * sc, rep['identity']
    if alt_q:   # (iii) PROP-140: Q_up1 を同じ口 (load・per_seed) で通すと保存の p134/qz の z と一致
        te = pd.read_parquet(os.path.join(PR, SETS['h']))
        for s in (7, 17):
            m, Z = per_seed(te, load(os.path.join(PR, f'p134/q_up1/fp_single_all_q_up1_s{s}_last.pt'), os.path.join(PR, f'p134/q_up1/fp_merged_all_q_up1_s{s}_last.pt')))
            ref = np.load(os.path.join(PR, f'p134/qz/h_q_up1_s{s}.npz'))
            assert (ref['molecule_id'].astype(str) == m).all()
            d = float(np.abs(ref['z'] - Z).max()); sc = float(np.median(np.abs(ref['z']).max(1)))
            rep['identity'][f'h_q_up1_s{s}'] = dict(maxabs=d, scale=sc)
            assert d <= 1e-3 * sc, rep['identity']
    log('identity ok', json.dumps(rep['identity']))
    # up1 (PROP-140: --q-tag の ckpt)
    up = json.load(open(args.q_sha))
    tag = args.q_tag; mean_nm = tag[2:] if tag.startswith('q_') else tag
    rep['q'] = dict(dir=args.q_dir, tag=tag, sha_json=os.path.relpath(args.q_sha, ROOT) if os.path.isabs(args.q_sha) else args.q_sha)
    nets = {}
    for s in (7, 17):
        a, b = f'{args.q_dir}/fp_single_all_{tag}_s{s}_last.pt', f'{args.q_dir}/fp_merged_all_{tag}_s{s}_last.pt'
        for f in (a, b):
            assert sha256(os.path.join(PR, f)) == up[f], f
        nets[s] = load(os.path.join(PR, a), os.path.join(PR, b))
    os.makedirs(OUT, exist_ok=True)
    for name in sets:
        rel = SETS[name]
        t1 = time.time()
        te = pd.read_parquet(os.path.join(PR, rel))
        zs = {}
        for s in (7, 17):
            m, Z = per_seed(te, nets[s])
            nz = np.abs(Z).sum(1) > 0
            assert nz.mean() > 0.99 and np.isfinite(Z).all(), (name, s, nz.mean())
            assert set(m) == set(te.molecule_id.astype(str)) and len(m) == te.molecule_id.nunique()
            np.savez(os.path.join(OUT, f'{name}_{tag}_s{s}.npz'), molecule_id=m, z=Z)
            zs[s] = (m, Z, int((~nz).sum()))
        assert (zs[7][0] == zs[17][0]).all()
        np.savez(os.path.join(OUT, f'{name}_{mean_nm}.npz'), molecule_id=zs[7][0], z=(0.5 * (zs[7][1] + zs[17][1])).astype(np.float32))
        rep['sets'][name] = dict(src=rel, n=len(zs[7][0]), zero_s7=zs[7][2], zero_s17=zs[17][2], secs=round(time.time() - t1, 1))
        log(name, rep['sets'][name])
    rep['out_sha'] = {f: sha256(os.path.join(OUT, f))[:16] for f in sorted(os.listdir(OUT)) if f.split('_')[0] in sets or f.rsplit('_' + mean_nm, 1)[0] in sets}
    rep['secs'] = round(time.time() - t0, 1)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'qz_up1.json' if not args.sets and not alt_q else ('qz_' + mean_nm + '.json') if not args.sets else f'qz_{"_".join(sets)}.json'), 'w'), indent=1)
    log('done', rep['secs'])


if __name__ == '__main__':
    main()
