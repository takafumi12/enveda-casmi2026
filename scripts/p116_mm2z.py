"""PROP-116 段 0b: MM2-A の qfull の z を作る (v5 の pc_runner と同じ作り: 分子ごとの先頭 16 行・256 分子ずつ・seed 7 と 17 の pair_logits の
spectrum 平均 → 2 seed の平均)。先に e180_400 で v5 の run の p096_qz.npz を再現するかを確かめる (再現しなければ assert で落ちる)。
出力: data/processed/p116/mm2z/<lane>.npz (molecule_id・z、git 外)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p116_mm2z.py
"""
import json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.channels import pubfp  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
QD = os.path.join(PR, 'kaggle_assets/casmi26-p103-own')
RUN = os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle')
OUT = os.path.join(PR, 'p116/mm2z')
NB = 10226


def zs_of(te, nets_list):
    g_all = [(str(m), s.iloc[:16].reset_index(drop=True)) for m, s in te.groupby('molecule_id', sort=False)]
    Z = {}
    for s0 in range(0, len(g_all), 256):
        g = [x[1] for x in g_all[s0:s0 + 256]]
        off = np.cumsum([0] + [len(x) for x in g])
        zs = []
        for nets in nets_list:
            o, _ = pubfp.pair_logits(g, nets, device='cuda', nbits=NB)
            zz = np.zeros((len(g), NB), np.float32)
            for i in range(len(g)):
                zz[i] = o[off[i]:off[i + 1]].mean(0)
            zs.append(zz)
        for i in range(len(g)):
            Z[g_all[s0 + i][0]] = (0.5 * (zs[0][i] + zs[1][i])).astype(np.float32)
    return Z


def main():
    import torch
    assert torch.cuda.is_available()
    t0 = time.time()
    nets = [pubfp.load_pair(os.path.join(QD, f'fp_single_all_qfull_s{s}_last.pt'), os.path.join(QD, f'fp_merged_all_qfull_s{s}_last.pt'),
                            device='cuda', nbits=NB) for s in (7, 17)]
    os.makedirs(OUT, exist_ok=True)
    # 再現の確認 (e180_400)
    te = pd.read_parquet(os.path.join(RUN, 'input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'))
    Z = zs_of(te, nets)
    d = np.load(os.path.join(RUN, 'working/p096_qz.npz'))
    ref = dict(zip(d['molecule_id'].astype(str), d['z']))
    dif = [float(np.abs(Z[m] - ref[m]).max()) for m in ref]
    scale = float(np.median([np.abs(ref[m]).max() for m in ref]))
    chk = dict(n=len(dif), maxabs_max=max(dif), maxabs_median=float(np.median(dif)), ref_scale=scale)
    print('[p116 mm2z] e180_400 の再現', json.dumps(chk), flush=True)
    assert max(dif) < 1e-3 * scale, chk
    res = dict(check_e180_400=chk, lanes={})
    for l in ('mm2a_0', 'mm2a_1', 'mm2a_2'):
        te = pd.read_parquet(os.path.join(PR, f'p111/judge/comp/{l}/test.parquet'))
        Z = zs_of(te, nets)
        mids = list(Z); A = np.stack([Z[m] for m in mids])
        nz = np.abs(A).sum(1) > 0
        assert nz.mean() > 0.99 and np.isfinite(A).all(), (l, nz.mean())
        np.savez(os.path.join(OUT, f'{l}.npz'), molecule_id=np.asarray(mids), z=A)
        res['lanes'][l] = dict(n=len(mids), zero=int((~nz).sum()))
        print(f'[p116 mm2z] {l} {len(mids)} 分子', flush=True)
    res['secs'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
    print('[p116 mm2z] done', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
