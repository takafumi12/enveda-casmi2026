"""PROP-073 gate 0 の集計: reach_<tag>.parquet → experiments/evidence/p073-g0/summary.json (R・N・新規率・p̂・得の算術・判定)。
線は experiments/evidence/p073-prereg/rules.json (数える前に固定)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p073_summary.py [--tag main]
"""
import argparse, json, os
from collections import Counter

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data/processed/p073')
EVD = os.path.join(ROOT, 'experiments/evidence/p073-g0')
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p073-prereg/rules.json')))
TIE = 0.0036


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def rate(mask):
    m = np.asarray(mask, bool)
    return dict(k=int(m.sum()), n=len(m), r=round(float(m.mean()), 4) if len(m) else None, ci=wilson(int(m.sum()), len(m)))


def le(col, s):
    return col.map(lambda x: x is not None and not (isinstance(x, float) and np.isnan(x)) and x <= s)


def arith(R, p, Lk, share):
    net = {k: round(share * R * p / int(k) - L, 5) for k, L in Lk.items()}
    pstar = {k: (round(int(k) * (TIE + L) / (share * R), 3) if R > 0 else None) for k, L in Lk.items()}
    return dict(net=net, best_net=max(net.values()), p_needed=pstar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    a = ap.parse_args()
    df = pd.read_parquet(os.path.join(OUT, f'reach_{a.tag}.parquet'))
    tg = pd.read_parquet(os.path.join(OUT, 'targets.parquet'), columns=['molecule_id', 'form_rank'])
    df = df.merge(tg, on='molecule_id', how='left')
    out = {}
    for sname, d in df.groupby('set'):
        o = dict(n=len(d), prep_fail=int((~d.prep_ok).sum()), charged=int((d.charge.fillna(0) != 0).sum()))
        d = d[d.prep_ok]
        R = {}
        for layer in ('a', 'b', 'c'):
            R[f'O_{layer}'] = rate(d[f'O_{layer}'])
            for s in (5, 25):
                R[f'L{s}_{layer}'] = rate(le(d[f'L_{layer}_best_rank'], s))
            for s in (5, 25, 100):
                R[f'W{s}_{layer}'] = rate(le(d[f'W_{layer}_best_rank'], s))
        for c in [c for c in d.columns if c.startswith('R_')]:
            R[c[2:]] = rate(d[c])
        o['R'] = R
        # 整合: 生成物で数えた R (L5 ∪ W25) = list か W の種から届く
        for layer in ('a', 'b', 'c'):
            via = le(d[f'L_{layer}_best_rank'], 5) | le(d[f'W_{layer}_best_rank'], 25)
            o[f'consistency_{layer}_L5_W25'] = int((via != d[f'R_{layer}_L5_W25']).sum())
        o['N_median'] = {c[2:]: float(d[c].median()) for c in d.columns if c.startswith('N_')}
        o['N_p90'] = {c[2:]: float(d[c].quantile(0.9)) for c in d.columns if c.startswith('N_')}
        o['new_frac_main'] = dict(median=float(d.new_frac_main.median()), mean=float(d.new_frac_main.mean()))
        o['n_w_cand_median'] = float(d.n_w_cand.median())
        o['n1_truth_median'] = float(d.n1_truth.median())
        o['L_same_formula_median'] = float(d.L_same_formula.median())
        # 修飾の型: oracle で届く分子の型 (1 分子に複数あり) と主の候補で届いた型
        for layer in ('a', 'b'):
            cnt = Counter()
            for x in d[f'O_{layer}_mods']:
                for m in json.loads(x):
                    cnt[m] += 1
            o[f'O_{layer}_mods'] = dict(cnt.most_common())
        o['O_srcs'] = dict(sum((Counter(json.loads(x)) for x in d.O_srcs), Counter()))
        h = d[d.R_b_L5_W25]
        o['main_hit_mods'] = h.hit_mod.value_counts().to_dict() if len(h) else {}
        o['main_hit_kind'] = h.hit_kind.value_counts().to_dict() if len(h) else {}
        # p̂ (届いた分子の条件付き hit@1、同点は悲観)
        if len(h):
            o['p_hat'] = dict(n=len(h), fp_hit1=round(float((h.p_fp_rank == 1).mean()), 4), mf_hit1=round(float((h.p_mf_rank == 1).mean()), 4),
                              fp_mrr=round(float((1 / h.p_fp_rank).mean()), 4), mf_mrr=round(float((1 / h.p_mf_rank).mean()), 4),
                              fp_rank_median=float(h.p_fp_rank.median()), mf_rank_median=float(h.p_mf_rank.median()),
                              sib_n_median=float(h.n_sib.median()), sib_fp_hit1=round(float((h.p_fp_rank_sib == 1).mean()), 4),
                              sib_mf_hit1=round(float((h.p_mf_rank_sib == 1).mean()), 4),
                              N_median_reached=float(h.N_b_L5_W25.median()),
                              fp_hit1_ci=wilson(int((h.p_fp_rank == 1).sum()), len(h)), mf_hit1_ci=wilson(int((h.p_mf_rank == 1).sum()), len(h)))
        else:
            o['p_hat'] = dict(n=0)
        # oracle で届く種の FPNet 順位 (層 a の全候補、W の種の選択の損)
        br = d.W_a_best_rank_all.dropna()
        o['oracle_seed_fp_rank'] = dict(n=len(br), q=br.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict()) if len(br) else {}
        if sname == 'T1':
            fr = d.form_rank
            o['formula_top1'] = round(float((fr == 1).mean()), 4)
            o['formula_top3'] = round(float(((fr >= 1) & (fr <= 3)).mean()), 4)
        # 得の算術
        Lk = RULES['L_k_own_jalt'] if sname == 'T1' else RULES['L_k_atk_e180']
        Rm = R['b_L5_W25']['r']
        ph = o['p_hat']
        o['arith'] = {}
        for share in (RULES['nowhere_share']['read'], RULES['nowhere_share']['sensitivity']):
            o['arith'][str(share)] = dict(p1=arith(Rm, 1.0, Lk, share),
                                         p_fp=arith(Rm, ph.get('fp_hit1', 0.0), Lk, share) if ph['n'] else None,
                                         p_mf=arith(Rm, ph.get('mf_hit1', 0.0), Lk, share) if ph['n'] else None,
                                         R_oracle_b_p1=arith(R['O_b']['r'], 1.0, Lk, share))
        o['R_times_p'] = dict(fp=round(Rm * ph.get('fp_hit1', 0.0), 4), mf=round(Rm * ph.get('mf_hit1', 0.0), 4), line=0.161)
        out[sname] = o
    # 判定 (主 = T1)
    t1 = out['T1']
    Rm, pf, pm = t1['R']['b_L5_W25']['r'], t1['p_hat'].get('fp_hit1', 0.0), t1['p_hat'].get('mf_hit1', 0.0)
    Nm = t1['N_median']['b_L5_W25']
    if Rm * pf >= 0.161 and Nm <= 5000:
        v = 'raise'
    elif Rm < 0.161:
        v = 'close_seed' + ('_oracle_only' if t1['R']['O_b']['r'] >= 0.161 else '')
    else:
        v = 'close_position' + ('_boundary_mf' if Rm * pm >= 0.161 else '')
    out['verdict'] = dict(rule=v, R_main=Rm, p_fp=pf, p_mf=pm, N_main_median=Nm, R_oracle_b=t1['R']['O_b']['r'])
    json.dump(out, open(os.path.join(EVD, f'summary_{a.tag}.json' if a.tag != 'main' else 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
