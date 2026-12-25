"""PROP-145 §7 の材料: 差を得の側・損の側に分け、「動く分子の量 × 1 分子あたりの影響」で並べる (記述、memory result-cause-quantity-times-effect)。

  EV1 (手元、分子ごとの差 = 交差 10 本 (R-fz の対) / 4 seed (R の対) の平均): 層ごとに 上がる・下がる分子の割合と平均の |Δrr|、
  D_EV1^x への寄与 (W_c × 割合 × 平均)。MM2-A の smoke の NB の出力 (p145 − p143、787 分子) も同じ形で
出力: experiments/evidence/p145-lb/updown.json (集計だけ)
起動: scripts/run_limited.sh --cores 1 (venv の python) scripts/p145/updown.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = '/path/to/enveda/data/processed'
EVI = os.path.join(ROOT, 'experiments/evidence')
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
EPS = 1e-9


def side(d):
    d = np.asarray(d, float); n = len(d)
    up, dn = d > EPS, d < -EPS
    return dict(n=n, up_frac=round(float(up.mean()), 4), down_frac=round(float(dn.mean()), 4),
                up_mean=round(float(d[up].mean()), 4) if up.any() else 0.0, down_mean=round(float(d[dn].mean()), 4) if dn.any() else 0.0,
                gain=round(float(d[up].sum() / n), 5), loss=round(float(d[dn].sum() / n), 5), net=round(float(d.mean()), 5))


def ev1(path, a, b):
    X = pd.read_parquet(path)
    assert len(X) == 1571
    d = X[a] - X[b]
    out = {c: side(d[X.layer == c]) for c in W}
    out['D_EV1x'] = dict(gain=round(sum(W[c] * out[c]['gain'] for c in W), 5), loss=round(sum(W[c] * out[c]['loss'] for c in W), 5),
                         net=round(sum(W[c] * out[c]['net'] for c in W), 5))
    return out


def main():
    res = dict(prop='PROP-145', what='得・損の側ごとの 量 × 1 分子あたりの影響 (記述)', eps=EPS)
    res['ev1_rfz'] = ev1(f'{PR}/p145/zpopw/ev1_pair.parquet', 'off_g', 'fz_g')
    rp = f'{PR}/p145/zpopw/ev1_pair_r.parquet'
    if os.path.exists(rp):
        res['ev1_r'] = ev1(rp, 'off_g', 'base_g')
    M = json.load(open(os.path.join(EVI, 'p145-lb/mm2a_nb_pair.json')))['pairs']['p145-p143']
    res['mm2a_smoke'] = dict(n=M['n'], up=M['up'], down=M['down'], net=M['d'], note='RR は 0/1/0.5… の離散。p145 − p143 の smoke の NB の出力')
    out = os.path.join(EVI, 'p145-lb/updown.json')
    json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
