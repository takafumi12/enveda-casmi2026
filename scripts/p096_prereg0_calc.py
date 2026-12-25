"""PROP-096 `p096-prereg0` の計算 (結果を開く前、ラベルは p095-g0 の形だけ): 経路 B で通ったときの LB の中心に使う E[δ_B | 通過] (設計レビュー 2 巡目 B6)。

事前: δ_B (AB + Q − AB の E180 MH 届く分子の iso の真の差) ~ N(+0.004, 0.006²) (§1.3 の Q の行 +0.004 (−0.010〜+0.014) を 2SD 幅と読む)、
      δ_Q (Q − AB) ~ N(−0.010, 0.015²) (Ahmed 1 本相当 −0.015・full1 −0.026 と AB 同等 0 の間) [どちらも仮定]
観測: δ ごとに `p095-g0` の F1 − AB (経路 Q) と F3 − AB (経路 B、雑音 1.0 / 1.5 倍) の分子ごとの差の形を同じ分子の組で 1 回 bootstrap し、
      §3.1 の OR の線 (共通の害の条件つき) を当てる。iso・rr・rec に同じ δ を足す (p096_power5 と同じ)
出力: E[δ_B | 通過]・E[δ_B | 経路 B だけで通過]・E[δ_B | 経路 Q で通過]・通過確率 → experiments/evidence/p096-prereg0/calc.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_prereg0_calc.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
EV = os.path.join(ROOT, 'experiments/evidence/p096-prereg0')


def main():
    R = pd.read_parquet(os.path.join(ROOT, 'data/processed/p095/g0_per_mol.parquet'))
    mh = R[(R.e180) & (R.has_mh) & (R.reach_window)]

    def d(a, q):
        if q == 'rec':
            return ((mh[f'rr_{a}'] > 0).astype(float) - (mh['rr_AB'] > 0).astype(float)).to_numpy()
        return (mh[f'{q}_{a}'] - mh[f'{q}_AB']).to_numpy(float)
    Q = {q: d('F1', q) for q in ('iso', 'rr', 'rec')}; B = {q: d('F3', q) for q in ('iso', 'rr', 'rec')}
    ok = np.all([np.isfinite(v) for v in list(Q.values()) + list(B.values())], axis=0)
    Q = {k: v[ok] - v[ok].mean() for k, v in Q.items()}; B0 = {k: v[ok] - v[ok].mean() for k, v in B.items()}
    n = int(ok.sum()); rng = np.random.default_rng(11); NS = 40000
    out = {}
    for sc in (1.0, 1.5):
        dq = rng.normal(-0.010, 0.015, NS); db = rng.normal(0.004, 0.006, NS)
        idx = rng.integers(0, n, (NS, n))

        def st(D, dl, scale=1.0):
            o = {}
            for q in ('iso', 'rr', 'rec'):
                x = D[q][idx] * scale + dl[:, None]
                o[q] = (x.mean(1), x.std(1, ddof=1) / np.sqrt(n))
            return o
        sq, sb = st(Q, dq), st(B0, db, sc)
        hurt = lambda s: (s['rr'][0] + 1.96 * s['rr'][1] < 0) | (s['rec'][0] + 1.96 * s['rec'][1] < 0)  # noqa: E731
        nh = ~hurt(sq) & ~hurt(sb)
        pq = (sq['iso'][0] >= -0.015) & nh
        pb = (sb['iso'][0] >= 0.005) & nh
        pas = pq | pb; bo = pb & ~pq
        out[f'sd_x{sc}'] = dict(p_pass=float(pas.mean()), p_b_only=float(bo.mean()), E_dB_prior=float(db.mean()),
                                E_dB_pass=float(db[pas].mean()), E_dB_b_only=float(db[bo].mean()), E_dB_q_path=float(db[pq].mean()),
                                E_obs_b_given_b_only=float(sb['iso'][0][bo].mean()))
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(n=n, prior=dict(dB=[0.004, 0.006], dQ=[-0.010, 0.015]), res=out), open(os.path.join(EV, 'calc.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
