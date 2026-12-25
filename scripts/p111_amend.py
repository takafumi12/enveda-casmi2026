"""PROP-111 p111-rule-amend (段 2 の後、段 3・A の新の腕を読む前): 床・L1 の検出力・SE_E の値だけを足す (R9、線の式は変えない)。
- 床 = p111-g1/floor.json の 5 組の平均差の RMS (seed 違いの学び直し、A の e1)。L1 の点の線 = max(+0.010, 2 × 床)
- L1 の検出力: gate_power.power (分子ごとの差を中心化して δ を足し、CI 下端 > 0 かつ平均 ≥ 線) を
  d の形 = 床の分子ごとの差 (seed 4-7 − 0-3、A 1,180) と、その形を SD 0.15・0.219 (p110 の δ − P) に広げたものの 3 つで、δ ∈ {0.01, 0.02, 0.03, 0.035}
  (床の差は動く分子 ~8.5% で、新の腕は B 行を足すのでもっと多くを動かしうる → SD を広げた行も並べる)
- SE_E = √((0.10·SE_c1)² + (0.515·SE_MB32)² + (0.385·SE_rest1172)²)。各 SE は p105-s1-judge の D の層の paired CI の幅 / 3.92
  (MB32 = mb32_insample n 32、rest1172 = a* 0.4 の rest n 1,172)。c1 (= 段 4' の A の Δpost) は A の床の分子ごとの SD を √n で (塊の deff 1.008)
出力: experiments/evidence/p111-rule/amend.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p111_amend.py
"""
import json, os, sys
from math import sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from gate_power import power  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence')


def main():
    fl = json.load(open(os.path.join(EV, 'p111-g1/floor.json')))
    floor = fl['floor_rms']; line = max(0.010, 2 * floor)
    per = pd.read_parquet(os.path.join(MAIN, 'processed/p111/floor_per_molecule.parquet'))
    d0 = (per['s4'] - per['base']).values
    sd0 = float(d0.std(ddof=1))
    shapes = {f'floor_sd{sd0:.3f}': d0, 'sd0.15': d0 / sd0 * 0.15, 'sd0.219': d0 / sd0 * 0.219}
    pw = {}
    for nm, d in shapes.items():
        for de in (0.0, 0.01, 0.02, 0.03, 0.035):
            r = power(d, de, min_diff=line, n_sim=4000, seed=111)
            pw[f'{nm}_d{de}'] = round(r['pass_prob'], 3)
    j = json.load(open(os.path.join(EV, 'p105-s1-judge/judge.json')))['lines']['D']
    mb = j['d']['layers']['mb32_insample']['ci']; rs = j['a']['ci']
    se_mb = (mb[1] - mb[0]) / 3.92; se_rest = (rs[1] - rs[0]) / 3.92
    se_c1 = fl['sd_per_mol_mean'] / sqrt(1180) * sqrt(1.008)
    se_E = sqrt((0.10 * se_c1) ** 2 + (0.515 * se_mb) ** 2 + (0.385 * se_rest) ** 2)
    out = dict(rule='p111-rule-amend', registered_before='段 3 (tune) と段 4 の A の新の腕を読む前。線の式は p111-rule のまま (R9)',
               floor=dict(rms=floor, sets={k: v['mean'] for k, v in fl['sets'].items()}, sd_per_mol=fl['sd_per_mol_mean'], L1_point_line=line,
                          src='experiments/evidence/p111-g1/floor.json'),
               L1_power=dict(method='gate_power.power: 分子ごとの差を中心化して δ を足し、正規近似の 95% CI 下端 > 0 かつ平均 ≥ L1 の点の線 (n_sim 4000)',
                             n_mol=len(d0), table=pw,
                             note='塊の deff 1.008 (p111-rule) は無視できる大きさ。δ = 0 の行は偽通過率'),
               SE_E=dict(value=round(se_E, 5), terms=dict(c1=round(0.10 * se_c1, 5), MB32=round(0.515 * se_mb, 5), rest1172=round(0.385 * se_rest, 5)),
                         se=dict(c1=round(se_c1, 5), MB32=round(se_mb, 5), rest1172=round(se_rest, 5)),
                         src='p105-s1-judge lines.D (mb32_insample の CI・a* 0.4 の rest の CI)、c1 は A の床の分子ごとの SD',
                         L4='E > −SE_E = ' + f'{-se_E:.4f}',
                         caveat='害の層の SE は p105 の D (枠の部品) の差の揺れ。ranker の学び直しは動く分子が多いかもしれず、SE を過小に見積もる側 (要確認、段 4 で実測の SE を並べる)'))
    os.makedirs(os.path.join(EV, 'p111-rule'), exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'p111-rule/amend.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
