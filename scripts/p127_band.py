"""PROP-127 帯の確定 (submission-p127-rule、smoke の後・push と LB の前、.venv、CPU 数分、rules.json band.reregister の 2 つ目)。

式は p127-rule の band (= p127_band0.compute) のまま。入れ替えるのは C2 の値だけ (PROP-125 §3.3 と同じ規則):
  C2  : NB の値 = smoke の 6 lane の NB の list を正解の key で採点 (lists.json の on・off と同じ run の α_d、per_mol_<lane>.parquet)。
        C − α_d = off − α_d (全分子)、守り − C = on − off (読む半分 crc32 % 2 = 1)、SE の分子ごとの差 = on − α_d (全分子)。
        C2a = mb32 (32 分子)、C2b = e180_400・rest_0〜2 の C2b の分子。GL の揺れは同じ run の差で消えるので足さない
  C1  : まとめた C + 守りの J の再生 (data/processed/p127/c0/per_mol.parquet、p127-c0 の band.json と同じ D)
  σ   : σ_T4 0.026 [仮] (PROP-121 の σ_GL の値を Web の T4 の上側の代理に、PROP-125 と同じ)
  前提: p127-c0 の S0・G-p126 と p127-smoke の identity.json の summary が全部通っていること (通らなければ帯を作らない)
記述の帯 (§3.3、読み・線は変えない):
  (i)   対 v5 (LB 0.399): C2 = NB の on − 手元の v5 (per_mol の base)、C1 = J の C − v5_J−′。v5 は手元の再生なので SE に σ_GL も足す
  (ii)  対 PROP-125 の β′ の LB (0.366、11-04 17:23): C2 = 同じ run の NB の on − β′ (nb_bp_allow)、C1 = J の まとめた C + 守り − β′ の
        まとめた C (p125/c0/preds.pkl の 8 seed の確率の平均 → p120_fit.ranks、p125-c0 agg と同じ作り)。τ は PROP-125 の 2 本の差の前例 τ_pair 0.005
        (別に τ の式 (主の帯と同じ) の幅も記録)
  (iii) C2a を除く (0.2·C1 + 0.6·C2b)  (iv) C1 を MM2-A (G_C1、手元の再生) で読む  (v) 守り単独の中心と public の分子数
  中心の感度の表 (C1 の重み × C2a の重み × ρ、rules.json band.sensitivity と同じ格子) を NB の値で
出力: experiments/evidence/p127-smoke/band.json (集計だけ、上書きしない、--force で)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p127_band.py [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p127_band0 as B0  # noqa: E402
import p127_c0 as C0  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.path.join(PR, 'p127/smoke')
EVS = os.path.join(ROOT, 'experiments/evidence/p127-smoke')
EVC = os.path.join(ROOT, 'experiments/evidence/p127-c0')
RULE = os.path.join(ROOT, 'experiments/evidence/p127-rule/rules.json')
LB_ALPHA_D, LB_V5, LB_BP = 0.393, 0.399, 0.366
C2B_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
W, RHO, RHO_LO, RHO_HI, SIG, N = B0.W, B0.RHO, B0.RHO_LO, B0.RHO_HI, B0.GL_SD, B0.N_PUB
TAU0, TAU_PAIR = 0.010, 0.005


def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def prereq():
    ic = json.load(open(os.path.join(EVC, 'identity.json')))
    sm = json.load(open(os.path.join(EVS, 'identity.json')))['summary']
    keys = ('G0', 'G1', 'G2', 'G3', 'sub', 'judge_rebuild', 'G2prime_other_zero', 'S1', 'S4', 'S5', 'T', 'm4_guard_same')
    r = dict(S0=bool(ic['S0']['pass_']), G_p126_other0=bool(ic['G_p126'].get('pass_', True)),
             smoke={k: bool(sm[k]) for k in keys}, G4_over=sm['G4_over'], pred_max_abs=sm['pred_max_abs'])
    r['ok'] = bool(r['S0'] and r['G_p126_other0'] and all(r['smoke'].values()) and not r['G4_over'])
    return r


def nb_lane(lane):
    """smoke の lane の分子ごとの RR: on・off (lists.json)・α_d・β′ (per_mol_<lane>.parquet、同じ run)・v5 (base、手元の再生)"""
    import p125_identity as P1
    pm = pd.read_parquet(os.path.join(SM, f'per_mol_{lane}.parquet'))
    pm['molecule_id'] = pm.molecule_id.astype(str)
    W_ = os.path.join(SM, lane, 'kroot/kaggle/working')
    L = json.load(open(os.path.join(W_, 'p127/lists.json')))
    tr = pd.read_parquet(os.path.join(json.load(open(os.path.join(SM, lane, 'run.json')))['comp'], 'truth.parquet'))
    P1.mk_load()
    P1.mk_fill(tr.smiles.tolist() + [s for a in L.values() for v in a.values() for s in v])
    truth = {str(m): P1.mk(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    for nm in ('on', 'off'):
        x = P1.rr_of(L[nm], truth); pm['nb_' + nm] = pm.molecule_id.map(x)
    assert pm[['nb_on', 'nb_off', 'nb_alpha_d', 'nb_bp_allow', 'base']].notna().all().all(), (lane, '欠けた分子')
    # 最終の submission.csv (stereo 除去) の RR = on の RR (identity の sub と同じ検査を値で)
    dsub = (pm.nb_sub - pm.nb_on).abs().max()
    assert dsub < 1e-12, (lane, 'submission ≠ on', dsub)
    pm['h'] = pm.molecule_id.map(B0.half)
    return pm


def bp_j():
    """β′ のまとめた C の J の分子ごとの RR (p125-c0 agg と同じ作り: 8 seed の確率の平均 → p120_fit.ranks)"""
    import p120_fit as FT
    import p123_fit as D
    P = pickle.load(open(os.path.join(PR, 'p125/c0/preds.pkl'), 'rb'))['preds']
    out = {}
    for l, path in (('j_c1np', D.JC1NP), ('j_c1x', D.JC1X)):
        F = pd.read_parquet(path); F['molecule_id'] = F.molecule_id.astype(str)
        F = D.rel(F, 'molecule_id')
        assert all(len(P[('bp_allow', sd, l)]) == len(F) for sd in FT.SEEDS8)
        m = np.mean([P[('bp_allow', sd, l)] for sd in FT.SEEDS8], axis=0)
        rk = FT.ranks(F, m)
        mids = sorted(F.molecule_id.unique())
        out[l] = pd.Series(FT.rr([int(rk.get(x, 0)) for x in mids]), index=mids)
    return out


def band(layers, c1_parts, d3, se_sd2_extra, tau_kind='main'):
    """layers: {'C1': 分子ごとの差 (全分子), 'C2a': ..., 'C2b': ...}、d3 = 中心の raw (D3_tt)。SE = 混ぜた SD と σ の二乗和 ÷ √124"""
    lay = dict(layers, C3=np.zeros(1))
    mu = sum(W[k] * lay[k].mean() for k in W)
    var = sum(W[k] * (lay[k].var() + lay[k].mean() ** 2) for k in W) - mu ** 2
    se = float(np.sqrt(var + se_sd2_extra) / np.sqrt(N))
    se_c2 = {k: float(lay[k].std(ddof=1) / np.sqrt(len(lay[k]))) for k in ('C2a', 'C2b')}
    se_ctr = float(np.sqrt((0.3 * se_c2['C2a']) ** 2 + (0.3 * se_c2['C2b']) ** 2))
    tau_main = float(np.sqrt(TAU0 ** 2 + ((RHO_HI - RHO_LO) / 2 * d3) ** 2 + (RHO * se_ctr) ** 2))
    tau = tau_main if tau_kind == 'main' else TAU_PAIR
    hw = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
    ctr = RHO * d3
    moved = {k: float((np.abs(v) > 1e-9).mean()) for k, v in layers.items()}
    pw = {f'{d:+.3f}': float(Phi((-hw - d) / se) + 1 - Phi((hw - d) / se)) for d in (0.0, -0.016, -0.024, -0.040, -0.064)}
    return dict(D3_tt_raw=float(d3), parts=c1_parts, rho=RHO, center=float(ctr), center_rho_range=[RHO_LO * d3, RHO_HI * d3],
                sd_mix=float(np.sqrt(var)), se=se, se_c2=se_c2, se_ctr=se_ctr, tau=tau, tau_kind=tau_kind, tau_main_formula=tau_main,
                half_width=hw, half_width_tau_main=float(np.sqrt((1.96 * se) ** 2 + tau_main ** 2)),
                delta=[float(ctr - hw), float(ctr + hw)], moved_frac=moved, power=pw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    out_f = os.path.join(EVS, 'band.json')
    assert a.force or not os.path.exists(out_f), f'{out_f} は既にある (上書きしない)'
    pre = prereq()
    assert pre['ok'], ('[p127 band] S0・G-p126・smoke の線が通っていない → 帯を作らず push しない', pre)
    rule = json.load(open(RULE))
    # ---- C1: まとめた C + 守りの J の再生 (p127-c0 band.json と同じ D)
    C = pd.read_parquet(os.path.join(PR, 'p127/c0/per_mol.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
    c = C0.series(C, 'tpos_c'); g = C0.series(C, 'tpos_1')
    fire = pd.Series(C.fire_1.values.astype(float), index=c.index)
    ref = B0.compute(c, g, fire)
    D = ref.pop('_D')
    bj = json.load(open(os.path.join(EVC, 'band.json')))
    assert abs(ref['band_vs_alpha_d']['center'] - bj['band_vs_alpha_d']['center']) < 1e-12, 'p127-c0 band.json を再現しない'
    J = {l: D[l] for l in ('j_c1np', 'j_c1x')}

    def jm(l, a_, r_, hs=(0, 1)):
        x = J[l][J[l].h.isin(hs)]
        return float((x[a_] - x[r_]).mean())

    def c1(a_, r_, hs=(0, 1)):
        return (jm('j_c1np', a_, r_, hs) + jm('j_c1x', a_, r_, hs)) / 2

    def c1_mol(a_, r_):
        return np.concatenate([(J[l][a_] - J[l][r_]).values for l in J])

    # β′ の J (分子の並びは D[l] と同じにする)
    BJ = bp_j()
    jmids = {l: sorted(C[C.lane == l].molecule_id.unique()) for l in J}
    for l in J:
        assert len(J[l]) == len(jmids[l]) == len(BJ[l]), (l, len(J[l]), len(jmids[l]), len(BJ[l]))
    # D[l] の行の順 = B[(l,'v5jp')] の index の順 (p127_band0.compute)。その index を取り直して β′ を並べる
    import p124_s0 as S4
    Bv = S4.bases()
    for l in J:
        b = Bv[(l, 'v5jp')]; b = b[b.index.isin(set(jmids[l]))]
        J[l] = J[l].assign(bp=BJ[l].reindex(b.index.astype(str)).values)
        assert not J[l].bp.isna().any(), (l, 'β′ の J に居ない分子')
    # ---- C2: NB の値
    pm = {l: nb_lane(l) for l in ['mb32'] + C2B_LANES}
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert not c2b.duplicated(['molecule_id']).any(), 'C2b の分子が lane をまたいで重複'
    Lc2 = {'C2a': c2a, 'C2b': c2b}

    def m2(ly, a_, r_, read=False):
        x = Lc2[ly]; x = x[x.h == 1] if read else x
        return float((x[a_] - x[r_]).mean())

    def d3tt(c1v, c2a_v, c2b_v):
        return 0.2 * c1v + 0.3 * c2a_v + 0.3 * c2b_v

    res = dict(prop='PROP-127', id='submission-p127-rule', stage='帯の確定 (smoke の後・push と LB の前、rules.json band.reregister の 2 つ目)', prereq=pre,
               pair='Δ1 = LB(C の NB の β″_abs + 守り θ=1) − LB(α_d NB 0.393)、同じ public 124 分子・同じ Web の T4・同じ上流',
               src=dict(C2='smoke の NB (data/processed/p127/smoke/per_mol_<lane>.parquet + <lane>/kroot/.../p127/lists.json)',
                        C1='data/processed/p127/c0/per_mol.parquet (まとめた C + 守り、J は v5_J−′)',
                        beta_prime_J='data/processed/p125/c0/preds.pkl (β′ の 8 seed の確率の平均)'),
               n=dict(C2a=int(len(c2a)), C2b=int(len(c2b)), C2a_read=int((c2a.h == 1).sum()), C2b_read=int((c2b.h == 1).sum()),
                      j_c1np=int(len(J['j_c1np'])), j_c1x=int(len(J['j_c1x']))))
    # ---- 主の帯 (対 α_d NB)
    p_ca = dict(C1_np=c1('C', 'ad'), C2a=m2('C2a', 'nb_off', 'nb_alpha_d'), C2b=m2('C2b', 'nb_off', 'nb_alpha_d'))
    p_gc = dict(C1_np=c1('G', 'C', (1,)), C2a=m2('C2a', 'nb_on', 'nb_off', True), C2b=m2('C2b', 'nb_on', 'nb_off', True))
    for p in (p_ca, p_gc):
        p['D3_tt'] = d3tt(p['C1_np'], p['C2a'], p['C2b'])
    raw = p_ca['D3_tt'] + p_gc['D3_tt']
    lay = {'C1': c1_mol('G', 'ad'), 'C2a': (c2a.nb_on - c2a.nb_alpha_d).values, 'C2b': (c2b.nb_on - c2b.nb_alpha_d).values}
    m = band(lay, dict(C_minus_alpha_all=p_ca, guard_minus_C_read=p_gc), raw, SIG ** 2)
    m['lb'] = [LB_ALPHA_D + x for x in m['delta']]
    m['layer_all_on_minus_alpha'] = {k: float(v.mean()) for k, v in lay.items()}
    m['prev'] = dict(p127_c0=dict(center=bj['band_vs_alpha_d']['center'], half_width=bj['band_vs_alpha_d']['half_width'], lb=bj['band_vs_alpha_d']['lb']),
                     p127_rule_provisional=dict(center=rule['band']['provisional']['center'], half_width=rule['band']['provisional']['half_width'],
                                                lb=rule['band']['provisional']['lb']))
    res['band_vs_alpha_d'] = m
    # ---- (i) 対 v5 (記述)
    q_ca = dict(C1_np=c1('C', 'v5'), C2a=m2('C2a', 'nb_off', 'base'), C2b=m2('C2b', 'nb_off', 'base'))
    q_ca['D3_tt'] = d3tt(q_ca['C1_np'], q_ca['C2a'], q_ca['C2b'])
    rv = q_ca['D3_tt'] + p_gc['D3_tt']
    lv = {'C1': c1_mol('G', 'v5'), 'C2a': (c2a.nb_on - c2a.base).values, 'C2b': (c2b.nb_on - c2b.base).values}
    v = band(lv, dict(C_minus_v5_all=q_ca, guard_minus_C_read=p_gc), rv, 2 * SIG ** 2)
    v['lb'] = [LB_V5 + x for x in v['delta']]; v['lb_center'] = LB_V5 + v['center']
    v['note'] = 'v5 は手元の再生 (per_mol の base)、NB の on と別の run なので SE に σ_GL と σ_T4 を両方足す。v5 0.399 = δ′ の本線 (第 2 段で置き換える相手)'
    res['desc_vs_v5'] = v
    # ---- (ii) 対 β′ の LB 0.366 (記述の第 2 の予測、B5)
    b_ca = dict(C1_np=c1('C', 'bp'), C2a=m2('C2a', 'nb_off', 'nb_bp_allow'), C2b=m2('C2b', 'nb_off', 'nb_bp_allow'))
    b_ca['D3_tt'] = d3tt(b_ca['C1_np'], b_ca['C2a'], b_ca['C2b'])
    rb = b_ca['D3_tt'] + p_gc['D3_tt']
    lb_ = {'C1': c1_mol('G', 'bp'), 'C2a': (c2a.nb_on - c2a.nb_bp_allow).values, 'C2b': (c2b.nb_on - c2b.nb_bp_allow).values}
    bb = band(lb_, dict(C_minus_bp_all=b_ca, guard_minus_C_read=p_gc), rb, SIG ** 2, tau_kind='pair')
    bb['lb'] = [LB_BP + x for x in bb['delta']]; bb['lb_center'] = LB_BP + bb['center']
    bb['lb_tau_main'] = [LB_BP + bb['center'] - bb['half_width_tau_main'], LB_BP + bb['center'] + bb['half_width_tau_main']]
    bb['check_bp_J_vs_p125_agg'] = {l: dict(bp_mrr=float(J[l].bp.mean()),
                                            p125_agg_mrr=json.load(open(os.path.join(ROOT, 'experiments/evidence/p125-c0/agg.json')))['j'][l]['bp_allow_agg']['mrr'])
                                    for l in J}
    bb['note'] = ('β′ の LB 0.366 は 11-04 17:23 に返った (p127-rule の凍結 11-03 21:52 の後、p127-rule-b5)。同じ上流・同じ Web の T4 の 2 本の差として '
                  'τ は PROP-125 の 2 本の差の前例 τ_pair 0.005 (τ の式の幅も lb_tau_main に)。記述の第 2 の予測で、読み・線・主の帯は変えない')
    res['desc_vs_beta_prime'] = bb
    # ---- (iii)〜(v) と感度
    G_C1 = dict(C_minus_alpha=float((D['C1'].C - D['C1'].ad).mean()), guard_minus_C_read=float((D['C1'][D['C1'].h == 1].G - D['C1'][D['C1'].h == 1].C).mean()))
    res['sens'] = dict(
        x2a=RHO * ((0.2 * p_ca['C1_np'] + 0.6 * p_ca['C2b']) + (0.2 * p_gc['C1_np'] + 0.6 * p_gc['C2b'])),
        c1_mm2a=RHO * (d3tt(G_C1['C_minus_alpha'], p_ca['C2a'], p_ca['C2b']) + d3tt(G_C1['guard_minus_C_read'], p_gc['C2a'], p_gc['C2b'])),
        c1_mm2a_note='G_C1 (MM2-A) は NB が無いので手元の再生、C2 は NB の値。模擬は効き目の推定に使わない (§4.1) との緊張あり (m3、PROP-125 の承認済みの前例)',
        G_C1=G_C1, c2a_share_of_raw=float(0.3 * (p_ca['C2a'] + p_gc['C2a']) / raw),
        guard_only_center=RHO * p_gc['D3_tt'], guard_only_mol_pub=RHO * p_gc['D3_tt'] * N)
    ld = {'C1_np': p_ca['C1_np'] + p_gc['C1_np'], 'C2a': p_ca['C2a'] + p_gc['C2a'], 'C2b': p_ca['C2b'] + p_gc['C2b']}
    grid = {}
    for w1 in (0.1, 0.2, 0.3, 0.5):
        for w2a in (0.1, 0.2, 0.3):
            w2b = 0.8 - w1 - w2a
            for r in (0.1, 0.35, 0.6, 1.0):
                grid[f'C1={w1}|C2a={w2a}|C2b={round(w2b, 2)}|rho={r}'] = round(r * (w1 * ld['C1_np'] + w2a * ld['C2a'] + w2b * ld['C2b']), 5)
    res['sensitivity'] = dict(layer_delta=ld, grid=grid, note='rules.json band.sensitivity と同じ格子 (C3 = 0.2 は差 0)、層の値を NB で置き換え')
    res['fire'] = {**{l: float(v.fire.mean()) for l, v in D.items() if l.startswith('j_')},
                   'nb_moved_on_vs_off': {ly: float(((x.nb_on - x.nb_off).abs() > 1e-9).mean()) for ly, x in Lc2.items()}}
    res['sigma'] = dict(sigma_T4=SIG, note='Web の T4 の z の違い (手元に無い) の分子ごとの SD 0.026 [仮、PROP-121 の σ_GL の値を上側の代理]。'
                                         'NB の C2 は同じ run の差なので σ_GL は足さない (対 v5 だけ両方)')
    res['fixed'] = dict(rho=RHO, rho_range=[RHO_LO, RHO_HI], tau0=TAU0, tau_pair=TAU_PAIR, w=W, n_lb=N, alpha_j=B0.ALPHA_J)
    res['reading'] = dict(stage2=rule['stage2']['record'], unchanged='第 2 段の読み・線・予期せぬの定義は p127-rule (26c6f6a) のまま。この json は帯の確定と記述の帯を足すだけ',
                          unexpected_U3='LB − 0.393 が band_vs_alpha_d.delta の外')
    json.dump(res, open(out_f, 'w'), indent=1, ensure_ascii=False, default=float)
    s = lambda b: dict(center=round(b['center'], 4), hw=round(b['half_width'], 4), lb=[round(x, 3) for x in b['lb']], D3=round(b['D3_tt_raw'], 4), se=round(b['se'], 4), tau=round(b['tau'], 4))
    print(json.dumps(dict(prereq=pre['ok'], main=s(m), parts=dict(ca=p_ca, gc=p_gc), vs_v5=s(v), vs_bp=dict(s(bb), lb_tau_main=[round(x, 3) for x in bb['lb_tau_main']], parts=b_ca),
                          bpJ=bb['check_bp_J_vs_p125_agg'], sens={k: v_ for k, v_ in res['sens'].items() if not k.endswith('note')}, n=res['n']),
                     ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
