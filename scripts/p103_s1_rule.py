"""[PROP-103 段 1] A4 の止める線と群ごとの損 d の線を、作り直しの結果を見る前に §3 の模型から導く (p103-s1-rule)。

模型 (§3、c9ef4b8 で固定): lhs(s, d) = p·[((1−q)+q·s)·P_keep(g−d) − (1−q)·P_keep(g)]、P_keep(g) = Φ((0.023−g)/0.020)、
止める = 最も有利な p_max 0.6・q_max 0.9・s = 1 (A4) でも lhs < D_rem·r (r 0.0012/日)。d について解いて d_stop(D_rem)。
群の順 (安い順) と費用の中心は p103-s0 の A4 の表。群 i を測った後の D_rem = 11 − 済んだ群の費用の和
(11 = 段 1〜3 の 4 日 + A4 の追加の中心 7 日)。
読む量: d̂ = d₀_pool (−0.001) + Σ 測った群の d_i + Σ 未測の群の事前の中心。d̂ < d_stop(D_rem) で止める。
判別力 (R2): PROP-102 s3 の腕どうしの分子ごとの差 (own3d_fix_q − own_d_q_fix: 表と D の作り直しの揺れ) を中心化し、
真の d_i = 事前の中心として、群 i の Pc を分子の復元抽出で模擬 → 「d̂ < d_stop」の偽の発火率。> 0.10 の群は
2 回の作り直し (ranker の seed 違い・行の抜き取り違い) の平均の d で読む。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s1_rule.py
"""
import json, math, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1-rule')
G, R_DAY, P_MAX, Q_MAX, D0_POOL = 0.041, 0.0012, 0.6, 0.9, -0.001
F1, F_MB, F_E = 0.10, 0.515, 0.385
# (群, 中間ファイル, 費用の中心 日, d の事前 [lo, hi]) — p103-s0 の表
GROUPS = [('O7', 'sergiomalv ChEBI・LMSD (engine 2 の pool)', 0.75, (-0.003, 0.003)),
          ('O1O2', 'pctier + 知名度 (枠)', 1.625, (-0.010, 0.005)),
          ('O3O8', 'COCONUT bank + PCL (engine 2 の pool)', 1.125, (-0.006, 0.006)),
          ('O6', 'megayak の模擬の行 (engine 2 の ranker b)', 1.75, (-0.010, 0.005)),
          ('O5', 'rank_train (engine 2 の ranker a)', 1.75, (-0.010, 0.005))]


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def p_keep(g):
    return phi((0.023 - g) / 0.020)


def lhs(d, s=1.0, p=P_MAX, q=Q_MAX, g=G):
    return p * (((1 - q) + q * s) * p_keep(g - d) - (1 - q) * p_keep(g))


def d_stop(d_rem, **kw):
    lo, hi = -0.2, 0.05            # lhs は d の単調増加 → 二分法
    for _ in range(100):
        mid = (lo + hi) / 2
        if lhs(mid, **kw) < d_rem * R_DAY:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def main():
    os.makedirs(EV, exist_ok=True)
    pm = pd.read_parquet(os.path.join(MAIN, 'processed/p102/s3_per_molecule.parquet'))
    mbnp = pm[(pm.panel == 'mb116') & (~pm.pep.astype(bool))]
    parts = {'jnp_c1': pm[pm.panel == 'jnp_c1'], 'MB116_nonpep': mbnp, 'E180_400': pm[pm.panel == 'e180_400']}
    assert [len(v) for v in parts.values()] == [250, 32, 400], [len(v) for v in parts.values()]
    noise = {k: (v.rr_own3d_fix_q - v.rr_own_d_q_fix).to_numpy() for k, v in parts.items()}
    noise = {k: x - x.mean() for k, x in noise.items()}
    rng = np.random.default_rng(103)
    N = 20000

    def sim_pc():
        out = np.zeros(N)
        for k, w in (('jnp_c1', F1), ('MB116_nonpep', F_MB), ('E180_400', F_E)):
            x = noise[k]
            idx = rng.integers(0, len(x), size=(N, len(x)))
            out += w * x[idx].mean(1)
        return out
    sd_pc = float(np.std(sim_pc()))
    centers = {g: (lo + hi) / 2 for g, _, _, (lo, hi) in GROUPS}
    rows, done_cost, measured = [], 0.0, []
    for g, name, cost, pr in GROUPS:
        done_cost += cost
        d_rem = round(11.0 - done_cost, 3)
        line = d_stop(d_rem)
        prior_rest = sum(centers[h] for h, *_ in GROUPS if h not in measured + [g])
        # d̂ = d0 + Σ 測った (真 = 中心、雑音あり) + 未測の中心。測った群それぞれに独立の雑音
        k_meas = len(measured) + 1
        sims = D0_POOL + sum(centers[h] for h in measured + [g]) + prior_rest
        noise_sum = sum(sim_pc() for _ in range(k_meas))
        ff = float(np.mean(sims + noise_sum < line))
        ff2 = float(np.mean(sims + sum((sim_pc() + sim_pc()) / 2 for _ in range(k_meas)) < line))
        rows.append({'group': g, 'files': name, 'cost_days': cost, 'd_rem_after': d_rem, 'd_stop': line,
                     'd_prior': list(pr), 'd_prior_center': centers[g], 'dhat_if_all_center': round(sims, 4),
                     'per_group_line_alone': round(line - D0_POOL - (sum(centers.values()) - centers[g]), 4),
                     'false_fire': round(ff, 4), 'false_fire_mean2': round(ff2, 4),
                     'read_mean2': ff > 0.10})
        measured.append(g)
    out = {'model': 'lhs(d) = p·[((1−q)+q·s)·P_keep(g−d) − (1−q)·P_keep(g)], P_keep(g) = Φ((0.023−g)/0.020)',
           'params': {'g': G, 'r_day': R_DAY, 'p_max': P_MAX, 'q_max': Q_MAX, 's': 1.0, 'd0_pool': D0_POOL,
                      'd_rem_start': 11.0, 'pc': '0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400'},
           'd_stop_at_start': d_stop(11.0), 'd_stop_engine1_stage2': d_stop(4.0), 'd_stop_stage3_pre': d_stop(2.5),
           'noise_source': 'p102 s3 per-molecule rr_own3d_fix_q − rr_own_d_q_fix (中心化)', 'sd_pc_one_measure': round(sd_pc, 4),
           'groups': rows}
    json.dump(out, open(os.path.join(EV, 'rule.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
