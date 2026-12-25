"""[PROP-103 段 2] §3 段 2「配線」の記述: P2 − P1 の Pc と s12 − s11 の Pc を、判別力の経験分布 (p103-s2-rule と同じ雑音の源
= PROP-102 s3 の own3d_fix_q − own_d_q_fix、中心化して分子を復元抽出) と並べる。記述のみ (線に入れない)。

出力: experiments/evidence/p103-s2/p2_wire.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_p2wire.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p103_s1_rule as R1  # noqa: E402

ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')


def main():
    pm = pd.read_parquet(os.path.join(MAIN, 'processed/p102/s3_per_molecule.parquet'))
    mbnp = pm[(pm.panel == 'mb116') & (~pm.pep.astype(bool))]
    parts = {'jnp_c1': pm[pm.panel == 'jnp_c1'], 'MB116_nonpep': mbnp, 'E180_400': pm[pm.panel == 'e180_400']}
    assert [len(v) for v in parts.values()] == [250, 32, 400]
    noise = {k: (v.rr_own3d_fix_q - v.rr_own_d_q_fix).to_numpy() for k, v in parts.items()}
    raw_pc = sum(w * noise[k].mean() for k, w in (('jnp_c1', R1.F1), ('MB116_nonpep', R1.F_MB), ('E180_400', R1.F_E)))
    noise = {k: x - x.mean() for k, x in noise.items()}
    rng = np.random.default_rng(1032)
    N = 20000

    def sim_pc():
        out = np.zeros(N)
        for k, w in (('jnp_c1', R1.F1), ('MB116_nonpep', R1.F_MB), ('E180_400', R1.F_E)):
            x = noise[k]
            out += w * x[rng.integers(0, len(x), size=(N, len(x)))].mean(1)
        return out

    one = sim_pc()
    mean2 = (sim_pc() + sim_pc()) / 2
    sc = json.load(open(os.path.join(EV, 'p2_score.json')))['cmp']
    obs = {'P2avg_minus_P1': sc['p2avg_vs_p1']['Pc'], 'P2s11_minus_P1': sc['p2s11_vs_p1']['Pc'],
           'P2s12_minus_P1': sc['p2s12_vs_p1']['Pc'], 's12_minus_s11': sc['p2s12_vs_p2s11']['Pc']}
    ref = {'P2avg_minus_P1': mean2, 'P2s11_minus_P1': one, 'P2s12_minus_P1': one, 's12_minus_s11': one}
    out = {
        'source': 'processed/p102/s3_per_molecule.parquet の own3d_fix_q − own_d_q_fix (D と表の作り直しの揺れ)、中心化・分子を復元抽出 N=20000、seed 1032 (p103-s2-rule と同じ)',
        'raw_pc_of_noise_pair': round(float(raw_pc), 5),
        'sd_one': round(float(one.std()), 5), 'sd_mean2': round(float(mean2.std()), 5),
        'q025_q975_one': [round(float(np.quantile(one, q)), 5) for q in (0.025, 0.975)],
        'q025_q975_mean2': [round(float(np.quantile(mean2, q)), 5) for q in (0.025, 0.975)],
        'obs': {k: {'pc': round(v, 5), 'ref': 'mean2' if ref[k] is mean2 else 'one',
                    'pct_in_null': round(float(np.mean(ref[k] <= v)), 4),
                    'z': round(float(v / ref[k].std()), 2)} for k, v in obs.items()},
        'note': 's12 − s11 は 2 本の差なので本来の分布の SD は 1 本の √2 倍 (ここでは 1 本の分布と並べた記述)',
    }
    json.dump(out, open(os.path.join(EV, 'p2_wire.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
