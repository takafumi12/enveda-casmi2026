"""PROP-129 段 4 の LB (D+守り) の帯 (submission-p129d-rule、smoke・identity の後・LB の前、.venv、CPU 数分)。
式は experiments/evidence/submission-p129d-rule/rule.json の band (smoke の前に凍結) のまま数にする (新しく選ばない)。

  対 (主) : Δ_C = LB(D+守り θ 0.85066) − LB(δ_J+守り θ 1.88996、submission-p130-lb 0.369)
  対 (副) : Δ_A = LB(D+守り) − LB(δ+守り θ 1.954、submission-p128g-lb 0.372)
  中心    : ρ 0.35 (0.1〜0.6) × raw、raw = p129-s2 の守りの読む半分の D3_tt′ (C+守り 相手 0.006318、δ+守り 相手 0.012071)。
            lb-band-center-must-match-lb-pair: 中心は LB と同じ対 (同じ θ・同じ相手の守り) の上
  層      : 分子ごとの (D+守り − 相手+守り) の RR の差。C1 = J-c1np (D3_tt′ の C1)、C2a = mb32、C2b = e180_400・rest_0〜2 の C2b の分子、C3 = 0
            C2 は D の smoke の NB の list (p129/lists.json の on = D+守り、主の相手は同じ run の p128/lists.json の on = δ_J+守り、
            副の相手は 129 の版 2 の smoke の p128/lists.json の on = δ+守り、上流は同じ)。C1 は手元の再生 (まとめた C):
            D = p129/s2/pred の deltaLR_J 8 本 × p129/feat → agg → guard θ_D、δ_J+守り = p130/pred/ranks.pkl の ENS['delta_J_guard_all'][2]、
            δ+守り = p128_band.delta_j(1.954)
  SE      : 層の重み (C1 0.2・C2a 0.3・C2b 0.3・C3 0.2 は差 0) で混ぜた分子ごとの差の SD と 2·σ_T4² (別の Web の run どうし、130 と同じ) の
            二乗和 ÷ √124
  τ       : √(τ0² + ((ρ_hi − ρ_lo)/2 · raw)² + (ρ · SE_ctr)²)、SE_ctr = 中心の推定 (読む半分の D3_tt′) の SE
            (読む半分の分子ごとの差で 0.2·J-c1np・0.3·C2a・0.3·C2b の SE を二乗和、司令の指示「中心の推定の SE を幅に入れる」)
  帯      : 中心 ± √((1.96·SE)² + τ²)
前提: experiments/evidence/p129d-smoke/identity.json の pass_ が全部 true、answer_match_all.json が通過
記述: 読む半分の D3_tt′ を NB の list (C2) で数え直した値 (s2 の seed 平均との差 = smoke と手元のずれ)、C2 の NB と手元の再生の差、1 位の出入り、守りの発火
出力: experiments/evidence/submission-p129d-rule/band.json (上書きしない、--force で)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129d_band.py [--force] [--dry <smoke の dir>]
  --dry: 配線の確かめだけ (129 の版 2 の smoke を D の smoke の代わりに読む、前提を見ない、出力は scratch へ)
"""
import argparse, json, os, pickle, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as Q  # noqa: E402
import p128_band as PB  # noqa: E402
import c127  # noqa: E402
from c129 import agg  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM_D = os.path.join(PR, 'p129/smoke_d')
SM_129 = os.path.join(PR, 'p129/smoke')
EVS = os.path.join(ROOT, 'experiments/evidence/p129d-smoke')
EVR = os.path.join(ROOT, 'experiments/evidence/submission-p129d-rule')
OUT = os.path.join(EVR, 'band.json')
FEAT9 = os.path.join(PR, 'p129/feat')
LB_C, LB_A = 0.369, 0.372
TH_D, TH_C, TH_A = 0.8506554176272814, 1.8899601718792158, 1.9543314552835986
C2B_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
W, RHO, RHO_LO, RHO_HI, SIG, N, TAU0 = PB.W, PB.RHO, PB.RHO_LO, PB.RHO_HI, PB.SIG, PB.N, PB.TAU0
MK, rr_of, mk_fill = PB.MK, PB.rr_of, PB.mk_fill


def prereq():
    d = json.load(open(os.path.join(EVS, 'identity.json')))['pass_']
    m = json.load(open(os.path.join(EVS, 'answer_match_all.json')))
    r = dict(identity=d, answer_match=dict(verdict=m.get('verdict'), pass_=m.get('pass_')))
    w = bool(m.get('pass_'))
    ex = os.path.join(EVS, 'rest0_explain.json')   # 11-07: W′ の不一致を反実仮想で説明できたときの W (scripts/p129d_rest0_explain.py)
    if not w and os.path.exists(ex):
        e = json.load(open(ex))
        r['W_explain'] = e.get('W')
        w = bool(e.get('pass_') and (e.get('W') or {}).get('pass_'))
    r['W'] = w
    r['ok'] = bool(all(d.values()) and w)
    return r


def rr_pos(p):
    p = np.asarray(p)
    return np.where((p >= 1) & (p <= 25), 1.0 / np.maximum(p, 1), 0.0)


def nb_lane(lane, sm_d, sm_a, layer, half):
    Wd = os.path.join(sm_d, lane, 'kroot/kaggle/working')
    L9 = json.load(open(os.path.join(Wd, 'p129/lists.json')))
    L8 = json.load(open(os.path.join(Wd, 'p128/lists.json')))
    LA = json.load(open(os.path.join(sm_a, lane, 'kroot/kaggle/working/p128/lists.json')))
    SB = PB.sub_lists(os.path.join(Wd, 'submission.csv'))
    tr = pd.read_parquet(os.path.join(json.load(open(os.path.join(sm_d, lane, 'run.json')))['comp'], 'truth.parquet'))
    mk_fill(tr.smiles.tolist() + [s for v in (L9['on'], L8['on'], LA['on'], SB) for x in v.values() for s in x])
    truth = {str(m): MK.get(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    assert all(v is not None for v in truth.values()), (lane, '正解の metric key が無い')
    pm = pd.DataFrame(dict(molecule_id=sorted(truth)))
    pm['lane'] = lane
    pm['layer'] = pm.molecule_id.map(layer[lane])
    assert pm.layer.notna().all(), (lane, '層の無い分子')
    for nm, Lx in (('Dg', L9['on']), ('D', L9['off']), ('Cg', L8['on']), ('Ag', LA['on']), ('sub', SB)):
        pm[nm] = pm.molecule_id.map(rr_of(Lx, truth))
    assert pm[['Dg', 'D', 'Cg', 'Ag']].notna().all().all(), (lane, '欠けた分子')
    pm['h'] = pm.molecule_id.map(half[lane])
    assert pm.h.notna().all(), (lane, '半分の無い分子')
    return pm, float((pm['sub'] - pm.Dg).abs().max())


def local_c2(lane, RK):
    """C2 の手元の再生 (まとめた C): D+守り と δ_J+守り の RR (NB とのずれの記述)"""
    F = pd.read_parquet(os.path.join(FEAT9, f'{lane}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
    F['molecule_id'] = F.molecule_id.astype(str)
    mids = sorted(F.molecule_id.unique())
    P = np.array([pickle.load(open(os.path.join(PR, 'p129/s2/pred', f'deltaLR_J_s{sd}.pkl'), 'rb'))['P'][lane] for sd in SEEDS])
    s, r = agg.agg_scores('lambdarank', F.molecule_id.values, P)
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
    G, info = c127.guard(c127.ranked_table(D, drop_nosmiles=True), TH_D)
    t = G[G.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    eC = RK['ENS']['delta_J_guard_all']
    return pd.DataFrame(dict(Dg_loc=rr_pos(t.values), Cg_loc=rr_pos([eC.get((2, lane, m), 0) for m in mids]),
                             fire_D=info.fire.reindex(mids).fillna(False).astype(bool).values), index=mids)


def j_c1np(RK):
    l = 'j_c1np'
    F = pd.read_parquet(os.path.join(FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
    F['molecule_id'] = F.molecule_id.astype(str)
    mids = sorted(F.molecule_id.unique())
    P = np.array([pickle.load(open(os.path.join(PR, 'p129/s2/pred', f'deltaLR_J_s{sd}.pkl'), 'rb'))['P'][l] for sd in SEEDS])
    assert P.shape[1] == len(F)
    s, r = agg.agg_scores('lambdarank', F.molecule_id.values, P)
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
    Rt = c127.ranked_table(D, drop_nosmiles=True)
    G, info = c127.guard(Rt, TH_D)

    def tpos(R):
        return R[R.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int).values
    eC = RK['ENS']['delta_J_guard_all']
    X = pd.DataFrame(dict(D=rr_pos(tpos(Rt)), Dg=rr_pos(tpos(G)), Cg=rr_pos([eC.get((2, l, m), 0) for m in mids]),
                          fire_D=info.fire.reindex(mids).fillna(False).astype(bool).values, h=[Q.half_of(F)[m] for m in mids]), index=mids)
    DJ, hJ = PB.delta_j(TH_A)
    A = DJ[l]
    assert list(A.index) == mids and all(hJ[l][m] == X.h[m] for m in mids), 'J-c1np の分子・半分が δ と D で違う'
    X['Ag'] = A.dAg.values
    return X


def band(lay, raw, se_ctr):
    lay = dict(lay, C3=np.zeros(1))
    mu = sum(W[k] * lay[k].mean() for k in W)
    var = sum(W[k] * (lay[k].var() + lay[k].mean() ** 2) for k in W) - mu ** 2
    se = float(np.sqrt(var + 2 * SIG ** 2) / np.sqrt(N))
    tau = float(np.sqrt(TAU0 ** 2 + ((RHO_HI - RHO_LO) / 2 * raw) ** 2 + (RHO * se_ctr) ** 2))
    hw = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
    ctr = RHO * raw
    pw = {f'{d:+.3f}': float(PB.Phi((-hw - d) / se) + 1 - PB.Phi((hw - d) / se)) for d in (0.0, -0.016, -0.024, -0.040)}
    return dict(raw=float(raw), rho=RHO, center=float(ctr), center_rho_range=[RHO_LO * raw, RHO_HI * raw], sd_mix=float(np.sqrt(var)), se=se,
                se_ctr=float(se_ctr), tau=tau, half_width=hw, delta=[float(ctr - hw), float(ctr + hw)],
                moved_frac={k: float((np.abs(v) > 1e-9).mean()) for k, v in lay.items() if k != 'C3'}, out_prob_noise_only=pw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); ap.add_argument('--dry', default=None); a = ap.parse_args()
    out = OUT if not a.dry else os.path.join(os.environ.get('TMPDIR', '/tmp'), 'p129d_band_dry.json')
    assert a.dry or a.force or not os.path.exists(out), f'{out} は既にある (上書きしない)'
    rule = json.load(open(os.path.join(EVR, 'rule.json')))
    assert float(rule['arm']['guard']['theta']) == TH_D and abs(rule['partner']['main']['lb'] - LB_C) < 1e-12 and abs(rule['partner']['sub']['lb'] - LB_A) < 1e-12
    s2 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p129-s2/s2.json')))['guard']
    assert s2['theta_sel'] == TH_D and s2['theta_C'] == TH_C and s2['theta_A'] == TH_A
    raw_C, raw_A = s2['read_Dg_minus_Cg']['D3_tt_prime'], s2['read_Dg_minus_Ag']['D3_tt_prime']
    pre = prereq() if not a.dry else dict(ok=None, dry=a.dry)
    assert a.dry or pre['ok'], ('[p129d band] smoke の identity・答えの一致が通っていない → 帯を作らない', pre)
    sm_d = a.dry or SM_D
    S2 = pd.read_parquet(os.path.join(PR, 'p129/s2/s2_per_mol.parquet')); S2['molecule_id'] = S2.molecule_id.astype(str)
    layer = {l: S2[S2.lane == l].set_index('molecule_id').layer.to_dict() for l in ['mb32'] + C2B_LANES}
    half = {}
    for l in ['mb32'] + C2B_LANES:
        F = pd.read_parquet(os.path.join(FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        half[l] = Q.half_of(F)
    RK = pickle.load(open(os.path.join(PR, 'p130/pred/ranks.pkl'), 'rb'))
    assert RK['gridJ'][2] == TH_C
    J = j_c1np(RK)
    pm, dsub, shift = {}, {}, {}
    for l in ['mb32'] + C2B_LANES:
        pm[l], dsub[l] = nb_lane(l, sm_d, SM_129, layer, half)
        lc = local_c2(l, RK)
        x = pm[l].set_index('molecule_id').join(lc, how='left')
        shift[l] = dict(n=int(len(x)), Dg_nb_minus_loc=float((x.Dg - x.Dg_loc).mean()), Dg_moved=int(((x.Dg - x.Dg_loc).abs() > 1e-9).sum()),
                        Cg_nb_minus_loc=float((x.Cg - x.Cg_loc).mean()), Cg_moved=int(((x.Cg - x.Cg_loc).abs() > 1e-9).sum()),
                        fire_D_loc=float(x.fire_D.mean()))
    assert a.dry or max(dsub.values()) < 1e-12, ('submission ≠ D+守りの list', dsub)
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert not c2b.duplicated(['molecule_id']).any() and len(c2b) > 1000, 'C2b の分子'
    res = dict(prop='PROP-129', id='submission-p129d-rule', stage='LB の帯 (D の smoke・identity の後・LB の前、rule.json band の式のまま)', prereq=pre,
               theta=dict(D=TH_D, C=TH_C, A=TH_A), n=dict(C1_j_c1np=int(len(J)), C2a=int(len(c2a)), C2b=int(len(c2b)),
                                                          read=dict(C1=int((J.h == 1).sum()), C2a=int((c2a.h == 1).sum()), C2b=int((c2b.h == 1).sum()))),
               identity=dict(sub_minus_Dg_max=dsub), shift_nb_vs_local=shift, bands={})
    for nm, ref, raw, lb in (('vs_Cg', 'Cg', raw_C, LB_C), ('vs_Ag', 'Ag', raw_A, LB_A)):
        lay = {'C1': (J.Dg - J[ref]).values, 'C2a': (c2a.Dg - c2a[ref]).values, 'C2b': (c2b.Dg - c2b[ref]).values}
        rd = {'C1': (J.Dg - J[ref])[J.h == 1].values, 'C2a': (c2a.Dg - c2a[ref])[c2a.h == 1].values, 'C2b': (c2b.Dg - c2b[ref])[c2b.h == 1].values}
        se_ctr = float(np.sqrt(sum((w * rd[k].std(ddof=1) / np.sqrt(len(rd[k]))) ** 2 for k, w in (('C1', 0.2), ('C2a', 0.3), ('C2b', 0.3)))))
        b = band(lay, raw, se_ctr)
        b['lb_partner'] = lb; b['lb_center'] = lb + b['center']; b['lb'] = [lb + x for x in b['delta']]
        b['raw_src'] = f's2.json guard read_D{"g"}_minus_{ref}.D3_tt_prime (seed 平均の RR、読む半分)'
        b['desc_nb_read_D3_tt_prime'] = float(0.2 * rd['C1'].mean() + 0.3 * rd['C2a'].mean() + 0.3 * rd['C2b'].mean())
        b['desc_nb_full_D3_tt_prime'] = float(0.2 * lay['C1'].mean() + 0.3 * lay['C2a'].mean() + 0.3 * lay['C2b'].mean())
        b['layer_mean'] = {k: float(v.mean()) for k, v in lay.items()}
        fl = {}
        for k, X in (('C1_j_c1np', J), ('C2a', c2a), ('C2b', c2b)):
            a1, r1 = (X.Dg == 1.0), (X[ref] == 1.0)
            fl[k] = dict(n=int(len(X)), gained_top1=int((a1 & ~r1).sum()), lost_top1=int((~a1 & r1).sum()), moved=int(((X.Dg - X[ref]).abs() > 1e-9).sum()))
        b['top1_flips'] = fl
        res['bands'][nm] = b
    res['fire_D'] = dict(j_c1np=float(J.fire_D.mean()), **{l: shift[l]['fire_D_loc'] for l in shift})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p129d band]', out, json.dumps({k: dict(center=v['center'], hw=v['half_width'], lb=v['lb'], se=v['se'], tau=v['tau'], se_ctr=v['se_ctr'],
                                                   nb_read=v['desc_nb_read_D3_tt_prime']) for k, v in res['bands'].items()}, default=float), flush=True)
    print('[p129d band] shift', json.dumps(shift, default=float), flush=True)


if __name__ == '__main__':
    main()
