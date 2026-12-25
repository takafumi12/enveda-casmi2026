"""PROP-112 submission-p112-rule: LB の帯の SE を段 1 の分子ごとの差で確定する (§3.2)。

SE = 分子ごとの差の SD ÷ √124。SD は class 1 型 (PROP-111 の A の Δpost、fad5cbb0 − δ′ v4、1,180 分子) と
学習外型 (段 1 の 9c′ − δ′ v4 の post、E180 400 + rest1172) を f1 0.2 で混ぜた分布の SD。
帯 = 中心 ± √((1.96·SE)² + τ²) (τ は見込みの帯の半幅で 1.96 を掛けない)。中心・τ は p112-rule の登録値。
出力: experiments/evidence/submission-p112-rule/se.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path('/path/to/enveda')
OUT = ROOT / 'experiments/evidence/submission-p112-rule/se.json'
N_PUB = 124
CENTER, TAU, LB_REF = 0.003, 0.0055, 0.403  # p112-rule の登録値
F1 = 0.2

h = pd.read_parquet((ROOT / 'data/processed/p112/harm_per_molecule.parquet').resolve())
h['d'] = h.rr_9c - h.rr_base
a = pd.read_parquet(MAIN / 'data/processed/p111/judge/absorb_per_molecule.parquet')
assert len(a) == 1180 and a.dpost.notna().all(), 'A の分子ごとの Δpost が揃っていない'
d2 = h[h.layer.isin(['E180_400', 'rest1172'])].d
assert len(d2) == 1572, f'害の層の分子数が違う: {len(d2)}'
assert (h.d != 0).sum() > 0, '段 1 の差が全て 0 (配線を疑う)'


def mix_sd(d1, d2, f):
    m = f * d1.mean() + (1 - f) * d2.mean()
    return float(np.sqrt(f * (d1 ** 2).mean() + (1 - f) * (d2 ** 2).mean() - m ** 2))


res = {'n_pub': N_PUB, 'f1': F1, 'center': CENTER, 'tau': TAU, 'lb_ref_delta4': LB_REF,
       'class1_A': {'n': len(a), 'mean': float(a.dpost.mean()), 'sd': float(a.dpost.std(ddof=0))},
       'harm_E180_rest': {'n': len(d2), 'mean': float(d2.mean()), 'sd': float(d2.std(ddof=0))},
       'sensitivity': {}}
for f in (0.1, 0.2, 0.3):
    sd = mix_sd(a.dpost, d2, f)
    res['sensitivity'][str(f)] = {'sd': round(sd, 4), 'se': round(sd / np.sqrt(N_PUB), 4)}
sd = mix_sd(a.dpost, d2, F1)
se = sd / np.sqrt(N_PUB)
half = float(np.sqrt((1.96 * se) ** 2 + TAU ** 2))
res.update(sd=sd, se=se, half_width=half, band_delta=[CENTER - half, CENTER + half],
           band_lb=[LB_REF + CENTER - half, LB_REF + CENTER + half])
# 段 1 の実測の害で中心を計算し直した値 (記述、登録値は変えない)
harm_post = float(d2.mean())
res['center_recomputed_desc'] = {'class1_term': 0.2 * 0.028 * 0.85, 'harm_term': (1 - F1) * harm_post,
                                 'center': (0.2 * 0.028 * 0.85 + (1 - F1) * harm_post) * 0.7}
# 記述: §4.1 (ii) の −0.003 の線で真の +0.003 が落ちる率、帯の下端で落ちる率 (LB の揺れ SE だけ)
from math import erf, sqrt
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
res['p_fail_m0003_if_true_center'] = Phi((-0.003 - CENTER) / se)
res['p_fail_lower_if_true_center'] = Phi(((CENTER - half) - CENTER) / se)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
