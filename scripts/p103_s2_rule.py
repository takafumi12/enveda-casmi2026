"""[PROP-103 段 2 の前] δ′ に入れる O5・O6 の学習行の seed の規則と、段 2・段 3 前の線を g = −Δ1(δ4) で引き直して固定する (p103-s2-rule)。

(1) seed の規則 (d を見ない根拠): δ′ に入れる O5 (rank_train) ・O6 (megayak の模擬の行) の行は **seed 0** を使う。
    根拠 = builder の docstring の usage 行 (scripts/p103_s1_o5rows.py・p103_s1_o6rows.py、どちらも結果の前の commit) が
    `--seed 0` を本番の作り方として書いており、seed 1 は「学び直しの揺れを平均で読む」ための 2 本目として足したもの。
    seed 0 は O5・O6 とも d の良い側 (O5 −0.0052 対 −0.0151、O6 +0.0054 対 +0.0046) と知ったうえでの登録なので、
    **予報と線には seed 2 本の平均の d (d_O5 −0.0101・d_O6 +0.0050) を使い、seed 0 の値で得を数えない** (選んだ側の割り引き)。
    退けた案: 2 本の行を連ねる (O5 の A = np-examples 250 は 16 本以下の分子で query が同じ = 同じ group が重複し、測っていない物になる)
(2) 線: §3 の模型 (c9ef4b8) を g = 0.038 (PROP-102 段 4 の LB 0.425、Δ1 −0.038、ref 57623132) で解き直す。
    段 2 の読む量 d̂₂ = Σ 段 1 の測った d (0 − 0.0031 + 0.0017 + 0.0050 − 0.0101 = −0.0065) + d_E1、
    d_E1 = Pc(P2 − base_ag) (engine 1 と枠の pool・表・D・学習行・ranker を pool_v1 で作り直した腕、engine 2・pctier は base のまま = 群の isolation)。
    d₀_pool −0.001 は d_E1 の中で測られるので足さない。d̂₂ < d_stop(D_rem 4) で止める
(3) 判別力 (R2): 段 1 と同じ雑音の源 (PROP-102 s3 の own3d_fix_q − own_d_q_fix、D と表の作り直しの揺れ) で、真の d_E1 = −0.001 のときの
    偽の発火率を 1 本・2 本平均で → > 0.10 なら P2 は 2 本 (D seed 11・12、ranker を 2 組) の平均で読む
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_rule.py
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
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2-rule')
G_NEW = 0.038
D_S1 = {'O7': 0.0, 'O1O2': -0.0031, 'O3O8': 0.0017, 'O6': 0.0050, 'O5': -0.0101}
D_E1_PRIOR = (-0.010, 0.008)
D_E1_CENTER = -0.001


def main():
    os.makedirs(EV, exist_ok=True)
    pm = pd.read_parquet(os.path.join(MAIN, 'processed/p102/s3_per_molecule.parquet'))
    mbnp = pm[(pm.panel == 'mb116') & (~pm.pep.astype(bool))]
    parts = {'jnp_c1': pm[pm.panel == 'jnp_c1'], 'MB116_nonpep': mbnp, 'E180_400': pm[pm.panel == 'e180_400']}
    assert [len(v) for v in parts.values()] == [250, 32, 400]
    noise = {k: (v.rr_own3d_fix_q - v.rr_own_d_q_fix).to_numpy() for k, v in parts.items()}
    noise = {k: x - x.mean() for k, x in noise.items()}
    rng = np.random.default_rng(1032)
    N = 20000

    def sim_pc():
        out = np.zeros(N)
        for k, w in (('jnp_c1', R1.F1), ('MB116_nonpep', R1.F_MB), ('E180_400', R1.F_E)):
            x = noise[k]
            out += w * x[rng.integers(0, len(x), size=(N, len(x)))].mean(1)
        return out

    s1_sum = round(sum(D_S1.values()), 4)
    kw = dict(g=G_NEW)
    line2, line3 = R1.d_stop(4.0, **kw), R1.d_stop(2.5, **kw)
    dhat_center = s1_sum + D_E1_CENTER
    ff1 = float(np.mean(dhat_center + sim_pc() < line2))
    ff2 = float(np.mean(dhat_center + (sim_pc() + sim_pc()) / 2 < line2))

    def adopt_line(s, q, g=G_NEW):   # V(δ′) ≥ V(δ) を d について解く (採用の線、参考: LB の前に submission-p103-rule で正式登録)
        lo, hi = -0.2, 0.05
        rhs = (1 - q) * R1.p_keep(g)
        for _ in range(100):
            mid = (lo + hi) / 2
            if ((1 - q) + q * s) * R1.p_keep(g - mid) < rhs:
                lo = mid
            else:
                hi = mid
        return round(hi, 4)

    out = {
        'seed_rule': {
            'O5': 0, 'O6': 0,
            'reason': 'builder の usage 行 (結果の前の commit) が --seed 0 を本番の作り方としている。seed 1 は揺れを平均で読むための 2 本目',
            'known_at_registration': {'O5': {'s0': -0.0052, 's1': -0.0151}, 'O6': {'s0': 0.0054, 's1': 0.0046}},
            'discount': '予報・線には seed 2 本の平均の d を使う (seed 0 の値で得を数えない)',
            'rejected': '2 本の行を連ねる: O5 の A (np-examples 250) で query が同じ group が重複し、測っていない物になる'},
        'g': {'old': R1.G, 'new': G_NEW, 'source': 'PROP-102 段 4 の LB 0.425 (Δ1 −0.038、ref 57623132、STATE.yaml)'},
        'stage1_sum_measured': s1_sum,
        'd_e1_def': 'Pc(P2 − base_ag): engine 1 と枠の pool・表・D・学習行・ranker を pool_v1 で作り直した腕。engine 2・pctier は base のまま',
        'd_e1_prior': list(D_E1_PRIOR), 'd_e1_center': D_E1_CENTER,
        'd_stop_stage2': line2, 'd_stop_stage3_pre': line3,
        'd_stop_stage2_old_g': R1.d_stop(4.0), 'd_stop_stage3_pre_old_g': R1.d_stop(2.5),
        'd_e1_line_alone_stage2': round(line2 - s1_sum, 4),
        'false_fire_one': round(ff1, 4), 'false_fire_mean2': round(ff2, 4),
        'p2_read_mean2': ff1 > 0.10,
        'identity_I0': '|Pc(I0 − base_ag)| ≤ 0.002 (自前の builder の表で v2-pool を組み直した腕)、lib_max > 0 の候補数が base と一致',
        'adopt_line_ref': {f's{s}_q{q}': adopt_line(s, q) for s in (1.0,) for q in (0.5, 0.7, 0.9)},
    }
    json.dump(out, open(os.path.join(EV, 'rule.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
