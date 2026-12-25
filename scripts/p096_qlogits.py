"""PROP-096 段 0-c: Q (自前 FPNet、Ahmed の 10,226 bit) の分子ごとの logits を R の panel に出す。

1 seed の z = その seed の single と merged の対で `pubfp.pair_logits` (spectrum j = 0.5·(single_j + merged(分子))) を出し、分子の spectrum で平均
(= 0.5·(single の spectrum 平均 + merged))。spectrum は PubChem 経路と同じく test.parquet の分子ごとの行順の先頭 16 本。
出力: data/processed/p096/qz/<panel>_<tag>.npz (molecule_id・z float32 [n, 10226])。git 外
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p096_qlogits.py \
         --tag q_s7 --single data/processed/p096/fpnet/fp_single_all_q_s7_last.pt --merged data/processed/p096/fpnet/fp_merged_all_q_s7_last.pt
"""
import argparse, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.channels import pubfp  # noqa: E402

NB = 10226
PANEL_DIRS = {'e180_400': 'data/processed/p033/panels/e180_400', 'e180_rest1172': 'data/processed/p033/panels/e180_rest1172',
              'mb116': 'data/processed/p033/panels/mb116', 'j_np': 'data/processed/p096/panels/j_np',
              'j_e180': 'data/processed/p096/panels/j_e180', 'j_alt': 'data/processed/p096/panels/j_alt', 'h': 'data/processed/p096/panels/h'}
OUT = os.path.join(ROOT, 'data/processed/p096/qz')


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--single', required=True)
    ap.add_argument('--merged', required=True)
    ap.add_argument('--panels', default=','.join(PANEL_DIRS))
    a = ap.parse_args()
    assert torch.cuda.is_available()
    nets = pubfp.load_pair(os.path.join(ROOT, a.single), os.path.join(ROOT, a.merged), device='cuda', nbits=NB)
    os.makedirs(OUT, exist_ok=True)
    for p in a.panels.split(','):
        t0 = time.time()
        te = pd.read_parquet(os.path.join(ROOT, PANEL_DIRS[p], 'test.parquet'))
        groups, mids = [], []
        for mid, sub in te.groupby('molecule_id', sort=False):
            groups.append(sub.iloc[:16].reset_index(drop=True)); mids.append(str(mid))
        Z = np.zeros((len(groups), NB), np.float32)
        for s in range(0, len(groups), 256):
            g = groups[s:s + 256]
            out, st = pubfp.pair_logits(g, nets, device='cuda', nbits=NB)
            off = np.cumsum([0] + [len(x) for x in g])
            for i in range(len(g)):
                Z[s + i] = out[off[i]:off[i + 1]].mean(0)
        nz = np.abs(Z).sum(1) > 0
        assert nz.mean() > 0.99 and np.isfinite(Z).all(), (p, nz.mean())
        np.savez(os.path.join(OUT, f'{p}_{a.tag}.npz'), molecule_id=np.asarray(mids), z=Z)
        print(f'[p096 qz] {a.tag} {p} {len(mids)} 分子 (z 全ゼロ {int((~nz).sum())}) {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
