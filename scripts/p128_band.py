"""PROP-128 LB の絶対値の帯 (submission-p128-band、LB の前、.venv、CPU 数分)。§3.5 の式を PROP-127 (p127_band.py) の流儀のまま数にする (新しく選ばない)。

submission-p128-rule に入っているのは手元の D3 の差の帯だけで、§3.5 の LB の絶対値の帯 (対 α_d NB 0.393) が数として無かった (司令 11-04)。
  腕   : d = δ (守り off、kernel casmi26-p128d-src)、g = δ+守り θ = 1.954 (kernel casmi26-p128g-src)
  中心 : ρ 0.35 × raw。raw(d) = (δ − α_d の全分子の D3_tt)、raw(g) = raw(d) + (守り − δ の読む半分の D3_tt) (PROP-126 §8.1 R4・p127_band と同じ)
         D3_tt = 0.2·C1_np + 0.3·C2a + 0.3·C2b、C1_np = (J-c1np + J-c1x)/2 の腕 − v5_J−′ から α_d′ − v5 (−0.0015) を引く (α_d の J = v5_J−′ − 0.0015)
         読む半分 = 正解の key の crc32 % 2 = 1 (p128_fit.half_of、θ は半分 0 で選んだ)
  C2   : NB の値 = smoke の 5 lane (mb32 = C2a、e180_400・rest_0〜2 の C2b の分子) の NB の list (p128/lists.json の off・on) と、
         同じ run の α_d (p125/submission_alpha_d.csv)・β′ (p125/lists.json の bp_allow) を正解の metric key で採点 (25 本、p127_band と同じ作り)
  C1   : まとめた δ (p128-c0 の text 8 本、確率の平均で並べ raw の平均で守り) の J-c1np・J-c1x の再生 (p128-s1b の dA・dAg と一致を assert)
  SE   : 腕 − α_d の分子ごとの差 (全分子、C1 = J の 2 panel を合わせた分布) を test 型の層の重み (C1 0.2・C2a 0.3・C2b 0.3・C3 0.2 は差 0) で
         混ぜた SD と σ_T4 0.026 [仮] の二乗和 ÷ √124 (σ_GL は同じ run の差に含まれるので足さない)
  τ    : √(0.010² + (0.25·raw)² + (ρ·SE_ctr)²)、SE_ctr = √((0.3·SE_C2a)² + (0.3·SE_C2b)²)  (式は p125_rule・p127_band のまま)
  帯   : 中心 ± √((1.96·SE)² + τ²)
  2 本の差 (g − d): 中心 = ρ × (守り − δ の読む半分の D3_tt)、SE_pair = on − off の分子ごとの差 (全分子) と σ_T4、τ_pair 0.005 (PROP-125 の 2 本の差の前例)
記述の帯 (読み・線は変えない):
  (i)   対 v5 (LB 0.399): C2 = NB − 手元の v5 (per_mol9 の base)、C1 = J の腕 − v5_J−′。v5 は手元の再生なので SE に σ を 2 つ
  (ii)  対 PROP-125 の β′ (LB 0.366): C2 = 同じ run の NB の β′、C1 = J の腕 − β′ のまとめた C (p125/c0/preds.pkl)。τ_pair (τ の式の幅も)
  (iii) 対 PROP-127 (β″_abs+守り θ = 1、LB 未着): 式 = LB_127 + 中心_pair ± 幅_pair。中心_pair = 中心(腕、上の主の帯) − 中心_127 (p127_band0.compute を
        p127-c0 の再生 = まとめた β″_abs + 守り に掛けた同じ式の値)。SE_pair = 腕の NB − β″_abs+守りの手元の再生 (C2 = p128-s1b の bAg、C1 = p127-c0 の J) と σ 2 つ、
        τ_pair。参照に 手元の実物どうしの直の中心 ρ × D3_tt(腕 − β″_abs+守り、全分子) も
  感度: C2a を除く・C1 を MM2-A で読む (手元の再生)・格子 (C1 の重み × C2a の重み × ρ)
前提: p128-smoke の identity_summary (B2・G0・G3・E1・H5a・m5・S5・T 通過。H5b は線どおり不通過で、司令 11-04 の判断で shift.json の band を登録済み)
出力: experiments/evidence/p128-smoke/band.json (集計だけ、上書きしない、--force で)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p128_band.py [--force]
"""
import argparse, json, os, pickle, sys
from math import erf, sqrt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as Q  # noqa: E402
import p127_band0 as B0  # noqa: E402
import p124_s0 as S4  # noqa: E402
import c127  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.path.join(PR, 'p128/smoke')
EVS = os.path.join(ROOT, 'experiments/evidence/p128-smoke')
EVB = os.path.join(ROOT, 'experiments/evidence/p128-s1b')
OUT = os.path.join(EVS, 'band.json')
LB_ALPHA_D, LB_V5, LB_BP = 0.393, 0.399, 0.366
C2B_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
W, RHO, RHO_LO, RHO_HI, SIG, N, ALPHA_J = B0.W, B0.RHO, B0.RHO_LO, B0.RHO_HI, B0.GL_SD, B0.N_PUB, B0.ALPHA_J
TAU0, TAU_PAIR = 0.010, 0.005
MK = {}


def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------------------------------------------------------------- metric key (casmi.metric、キャッシュは読むだけ・書かない)
def _mk1(s):
    from casmi.metric import metric_key
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def mk_fill(smis):
    if not MK:
        for f in ('p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl', 'p125/mkey_local.pkl'):
            p = os.path.join(PR, f)
            if os.path.exists(p):
                MK.update(pickle.load(open(p, 'rb')))
    need = sorted({s for s in smis if isinstance(s, str) and s and s not in MK})
    if need:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
            for s, k in P.imap_unordered(_mk1, need, chunksize=256):
                MK[s] = k
    print('[p128 band] metric_key 新規', len(need), flush=True)


def rr_of(lists, truth):
    out = {}
    for m, t in truth.items():
        r = 0.0
        for i, s in enumerate((lists.get(m) or [])[:25]):
            if MK.get(s) == t:
                r = 1.0 / (i + 1); break
        out[m] = r
    return out


def sub_lists(f):
    d = pd.read_csv(f)
    return {str(m): [x for x in str(s).split(';') if x] for m, s in zip(d.molecule_id, d.smiles.fillna(''))}


# ---------------------------------------------------------------- 前提
def prereq():
    s = json.load(open(os.path.join(EVS, 'identity_summary.json')))['pass_']
    sh = json.load(open(os.path.join(EVS, 'shift.json')))
    need = ('B2', 'G0', 'G3', 'E1', 'H5a', 'm5', 'S5', 'T')
    u4 = json.load(open(os.path.join(EVS, 'u4.json')))
    r = dict(identity={k: bool(s[k]) for k in need}, H5b=bool(s['H5b']), H5b_note='線どおり不通過 → 量を shift.json で測り、司令 11-04 の判断で submission-p128-rule に登録済み',
             shift_band=bool('band' in sh), u4=bool(u4.get('pass_', u4.get('pass'))))
    r['ok'] = bool(all(r['identity'].values()) and r['shift_band'] and r['u4'])
    return r


# ---------------------------------------------------------------- C2: NB の lane
def nb_lane(lane, S9, half):
    Wd = os.path.join(SM, lane, 'kroot/kaggle/working')
    L = json.load(open(os.path.join(Wd, 'p128/lists.json')))
    AL = sub_lists(os.path.join(Wd, 'p125/submission_alpha_d.csv'))
    BP = json.load(open(os.path.join(Wd, 'p125/lists.json')))['bp_allow']
    SB = sub_lists(os.path.join(Wd, 'submission.csv'))
    tr = pd.read_parquet(os.path.join(json.load(open(os.path.join(SM, lane, 'run.json')))['comp'], 'truth.parquet'))
    mk_fill(tr.smiles.tolist() + [s for v in (L['on'], L['off'], AL, BP, SB) for x in v.values() for s in x])
    truth = {str(m): MK.get(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    assert all(v is not None for v in truth.values()), (lane, '正解の metric key が無い')
    pm = S9[S9.lane == lane].copy()
    assert len(pm) > 0, lane
    for nm, Lx in (('nb_off', L['off']), ('nb_on', L['on']), ('nb_alpha_d', AL), ('nb_bp_allow', BP), ('nb_sub', SB)):
        x = rr_of(Lx, truth); pm[nm] = pm.molecule_id.map(x)
    assert pm[['nb_off', 'nb_on', 'nb_alpha_d', 'nb_bp_allow']].notna().all().all(), (lane, '欠けた分子')
    # lane の NB は kernel g (守り on) = submission は on の list の stereo 除去 (m5 は sub.json で文字列一致済み)。RR で確かめる
    dsub = float((pm.nb_sub - pm.nb_on).abs().max())
    pm['h'] = pm.molecule_id.map(half[lane])
    assert pm.h.notna().all(), (lane, '半分の無い分子')
    return pm, dsub


# ---------------------------------------------------------------- C1: J のまとめた δ・β′・β″_abs+守り
def delta_j(th):
    import lightgbm as lgb
    FJ = json.load(open(os.path.join(PR, 'p128/c0/features.json')))
    models = [lgb.Booster(model_file=os.path.join(PR, 'p128/c0/models', f'delta_s{sd}.txt')) for sd in FJ['seeds']]
    feats = list(FJ['feats'])
    out, half = {}, {}
    for l in ('j_c1np', 'j_c1x'):
        F = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        pr = np.array([b.predict(F[feats]) for b in models]); rw = np.array([b.predict(F[feats], raw_score=True) for b in models])
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr.mean(0), r=rw.mean(0), a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values, i=np.arange(len(F))))
        mids = sorted(F.molecule_id.unique())
        Rt = c127.ranked_table(D, drop_nosmiles=True)
        Xg, info = c127.guard(Rt, th)

        def tpos(R):
            t = R[R.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
            return np.where((t >= 1) & (t <= 25), t, 0)
        out[l] = pd.DataFrame(dict(dA=Q.FT.rr(tpos(Rt)), dAg=Q.FT.rr(tpos(Xg)),
                                   fire=info.fire.reindex(mids).fillna(False).astype(bool).values), index=mids)
        half[l] = Q.half_of(F)
    return out, half


def bp_j():
    """β′ のまとめた C の J の分子ごとの RR (p125-c0 agg と同じ作り: 8 seed の確率の平均 → p120_fit.ranks)。p127_band.bp_j の写し"""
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


# ---------------------------------------------------------------- 帯 (p127_band.band と同じ式)
def band(layers, parts, d3, se_sd2_extra, tau_kind='main'):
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
    return dict(D3_tt_raw=float(d3), parts=parts, rho=RHO, center=float(ctr), center_rho_range=[RHO_LO * d3, RHO_HI * d3],
                sd_mix=float(np.sqrt(var)), se=se, se_c2=se_c2, se_ctr=se_ctr, tau=tau, tau_kind=tau_kind, tau_main_formula=tau_main,
                half_width=hw, half_width_tau_main=float(np.sqrt((1.96 * se) ** 2 + tau_main ** 2)),
                delta=[float(ctr - hw), float(ctr + hw)], moved_frac=moved, out_prob_noise_only=pw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    assert a.force or not os.path.exists(OUT), f'{OUT} は既にある (上書きしない)'
    pre = prereq()
    assert pre['ok'], ('[p128 band] smoke の前提が通っていない → 帯を作らない', pre)
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))
    th = float(s1['guard']['theta_value'])
    assert abs(th - 1.9543314552835986) < 1e-15, th
    s1b = json.load(open(os.path.join(EVB, 's1b.json')))
    S9 = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet')); S9['molecule_id'] = S9.molecule_id.astype(str)
    # 半分 (正解の key の crc32 % 2) は手元の δ の表から (p128-s1 と同じ)
    half = {}
    for l in ['mb32'] + C2B_LANES:
        F = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        half[l] = Q.half_of(F)
    # ---- C1 (J)
    DJ, hJ = delta_j(th)
    Bv = S4.bases()
    BPJ = bp_j()
    C7 = pd.read_parquet(os.path.join(PR, 'p127/c0/per_mol.parquet')); C7['molecule_id'] = C7.molecule_id.astype(str)
    J = {}
    for l in DJ:
        x = DJ[l].copy()
        x['v5'] = Bv[(l, 'v5jp')].reindex(x.index).values
        x['ad'] = x.v5 + ALPHA_J
        x['bp'] = BPJ[l].reindex(x.index).values
        c7 = C7[C7.lane == l].set_index('molecule_id')
        x['bAg'] = B0.cap_rr(c7.tpos_1.reindex(x.index).values)
        x['h'] = [hJ[l][m] for m in x.index]
        assert not x[['v5', 'bp', 'bAg']].isna().any().any(), (l, 'J の基準に居ない分子')
        J[l] = x
    # identity: J の dA・dAg − v5 が p128-s1b と一致 (全分子・読む半分)
    idJ = {}
    for l in J:
        for k, col in (('dA-v5', 'dA'), ('dAg-v5', 'dAg')):
            ref = s1b['compare'][k]['all']['cells'][l]['d']; got = float((J[l][col] - J[l].v5).mean())
            idJ[f'{k}|{l}|all'] = [got, ref]
        ref = s1b['compare']['dAg-dA']['read_half_delta']['cells'][l]['d']; x = J[l][J[l].h == 1]
        idJ[f'dAg-dA|{l}|read'] = [float((x.dAg - x.dA).mean()), ref]
        ref = s1b['compare']['dAg-bAg']['all']['cells'][l]['d']
        idJ[f'dAg-bAg|{l}|all'] = [float((J[l].dAg - J[l].bAg).mean()), ref]
    bad = {k: v for k, v in idJ.items() if abs(v[0] - v[1]) > 1e-9}
    assert not bad, ('[p128 band] J のまとめた δ が p128-s1b と違う', bad)
    print('[p128 band] J の identity 通過', len(idJ), flush=True)
    # ---- C2 (NB)
    pm, dsub = {}, {}
    for l in ['mb32'] + C2B_LANES:
        pm[l], dsub[l] = nb_lane(l, S9, half)
    assert max(dsub.values()) < 1e-12, ('submission ≠ on', dsub)
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert not c2b.duplicated(['molecule_id']).any() and len(c2b) > 1000, 'C2b の分子'
    Lc2 = {'C2a': c2a, 'C2b': c2b}
    # 記述: NB の RR と手元の再生 (s1b の dA・dAg) の差 (= shift.json のずれと同じ量のはず)
    nb_vs_replay = {ly: dict(off=float((x.nb_off - x.dA).mean()), on=float((x.nb_on - x.dAg).mean()),
                             moved_off=int(((x.nb_off - x.dA).abs() > 1e-9).sum()), moved_on=int(((x.nb_on - x.dAg).abs() > 1e-9).sum()))
                    for ly, x in Lc2.items()}

    def c1(a_, r_, hs=(0, 1)):
        return float(np.mean([(J[l][J[l].h.isin(hs)][a_] - J[l][J[l].h.isin(hs)][r_]).mean() for l in ('j_c1np', 'j_c1x')]))

    def c1_mol(a_, r_):
        return np.concatenate([(J[l][a_] - J[l][r_]).values for l in ('j_c1np', 'j_c1x')])

    def m2(ly, a_, r_, read=False):
        x = Lc2[ly]; x = x[x.h == 1] if read else x
        return float((x[a_] - x[r_]).mean())

    def d3tt(p):
        p['D3_tt'] = 0.2 * p['C1_np'] + 0.3 * p['C2a'] + 0.3 * p['C2b']
        return p

    def parts(nbcol, jcol, ref_nb, ref_j, read=False):
        hs = (1,) if read else (0, 1)
        return d3tt(dict(C1_np=c1(jcol, ref_j, hs), C2a=m2('C2a', nbcol, ref_nb, read), C2b=m2('C2b', nbcol, ref_nb, read)))

    ARM = {'d': ('nb_off', 'dA'), 'g': ('nb_on', 'dAg')}
    p_gc = parts('nb_on', 'dAg', 'nb_off', 'dA', read=True)          # 守り − δ (読む半分)

    def arm_band(arm, ref_nb, ref_j, extra, tau_kind, lb0):
        nbc, jc = ARM[arm]
        p_ca = parts('nb_off', 'dA', ref_nb, ref_j)                     # δ − 相手 (全分子)
        raw = p_ca['D3_tt'] + (p_gc['D3_tt'] if arm == 'g' else 0.0)
        lay = {'C1': c1_mol(jc, ref_j), 'C2a': (c2a[nbc] - c2a[ref_nb]).values, 'C2b': (c2b[nbc] - c2b[ref_nb]).values}
        pr = dict(delta_minus_ref_all=p_ca, **({'guard_minus_delta_read': p_gc} if arm == 'g' else {}))
        b = band(lay, pr, raw, extra, tau_kind)
        if lb0 is not None:
            b['lb'] = [lb0 + x for x in b['delta']]; b['lb_center'] = lb0 + b['center']
            b['lb_tau_main'] = [lb0 + b['center'] - b['half_width_tau_main'], lb0 + b['center'] + b['half_width_tau_main']]
        b['layer_all_arm_minus_ref'] = {k: float(v.mean()) for k, v in lay.items()}
        return b

    res = dict(prop='PROP-128', id='submission-p128-band', stage='LB の絶対値の帯 (LB の前、§3.5 の式を p127_band の流儀で、新しく選ばない)', prereq=pre,
               arms=dict(d='δ (守り off、casmi26-p128d-src)', g=f'δ+守り θ = {th} (casmi26-p128g-src)'),
               pair='Δ1 = LB(腕) − LB(α_d NB 0.393)、同じ public 124 分子・同じ Web の T4・同じ上流 (p125b)',
               src=dict(C2='smoke の NB (data/processed/p128/smoke/<lane>/kroot/kaggle/working: p128/lists.json・p125/submission_alpha_d.csv・p125/lists.json)',
                        C1='まとめた δ の J (p128-c0 の text 8 本、p128-s1b の dA・dAg と一致)', v5='p128/s1b/per_mol9 の base・v5_J−′',
                        beta_prime_J='p125/c0/preds.pkl', beta2_guard='p128/s1b/per_mol9 の bAg (= p127/c0/per_mol の tpos_1)・p127/c0/per_mol の J'),
               n=dict(C2a=int(len(c2a)), C2b=int(len(c2b)), C2a_read=int((c2a.h == 1).sum()), C2b_read=int((c2b.h == 1).sum()),
                      j_c1np=int(len(J['j_c1np'])), j_c1x=int(len(J['j_c1x']))),
               identity=dict(J_vs_s1b=idJ, sub_minus_on_max=dsub, nb_minus_replay=nb_vs_replay))
    # ---- 主の帯 (対 α_d NB)
    res['band_vs_alpha_d'] = {arm: arm_band(arm, 'nb_alpha_d', 'ad', SIG ** 2, 'main', LB_ALPHA_D) for arm in ('d', 'g')}
    # ---- 2 本の差 (g − d)
    lay = {'C1': c1_mol('dAg', 'dA'), 'C2a': (c2a.nb_on - c2a.nb_off).values, 'C2b': (c2b.nb_on - c2b.nb_off).values}
    pg = band(lay, dict(guard_minus_delta_read=p_gc), p_gc['D3_tt'], SIG ** 2, 'pair')
    pg['center_check'] = res['band_vs_alpha_d']['g']['center'] - res['band_vs_alpha_d']['d']['center']
    pg['note'] = ('同じ上流・同じ Web の T4 の 2 kernel の差。τ は PROP-125 の 2 本の差の前例 τ_pair 0.005 (τ の式の幅は half_width_tau_main)。'
                  'R4 の 2 kernel の照合で上流 (GL/ICE・e1) が一致しなければ、その差を τ_pair に足して LB の前に登録し直す')
    res['pair_g_minus_d'] = pg
    # ---- (i) 対 v5
    res['desc_vs_v5'] = {arm: arm_band(arm, 'base', 'v5', 2 * SIG ** 2, 'main', LB_V5) for arm in ('d', 'g')}
    # ---- (ii) 対 β′
    res['desc_vs_beta_prime'] = {arm: arm_band(arm, 'nb_bp_allow', 'bp', SIG ** 2, 'pair', LB_BP) for arm in ('d', 'g')}
    res['desc_vs_beta_prime']['note'] = 'β′ の LB 0.366 (PROP-125、11-04)。同じ run の NB の β′ との差。τ_pair (τ の式の幅は lb_tau_main)'
    # ---- (iii) 対 PROP-127 (β″_abs+守り θ = 1、LB 未着 → 式だけ)
    c7 = pd.Series(B0.cap_rr(C7.tpos_c.values), index=pd.MultiIndex.from_arrays([C7.lane, C7.molecule_id]))
    g7 = pd.Series(B0.cap_rr(C7.tpos_1.values), index=pd.MultiIndex.from_arrays([C7.lane, C7.molecule_id]))
    f7 = pd.Series(C7.fire_1.values.astype(float), index=g7.index)
    r7 = B0.compute(c7, g7, f7, src=dict(rows='data/processed/p127/c0/per_mol.parquet (まとめた β″_abs + 守り θ=1)'))
    r7.pop('_D')
    ctr7 = r7['band_vs_alpha_d']['center']
    lc = Lc2
    d127 = {}
    for arm in ('d', 'g'):
        nbc, jc = ARM[arm]
        lay = {'C1': c1_mol(jc, 'bAg'), 'C2a': (lc['C2a'][nbc] - lc['C2a'].bAg).values, 'C2b': (lc['C2b'][nbc] - lc['C2b'].bAg).values}
        direct = d3tt(dict(C1_np=c1(jc, 'bAg'), C2a=float(lay['C2a'].mean()), C2b=float(lay['C2b'].mean())))
        b = band(lay, dict(direct_all=direct), direct['D3_tt'], 2 * SIG ** 2, 'pair')
        ctr = res['band_vs_alpha_d'][arm]['center'] - ctr7
        hw = b['half_width']
        d127[arm] = dict(center=float(ctr), half_width=hw, delta=[float(ctr - hw), float(ctr + hw)], half_width_tau_main=b['half_width_tau_main'],
                         se=b['se'], tau=b['tau'], center_direct=b['center'], direct_parts=direct, moved_frac=b['moved_frac'],
                         formula=f'LB(p128{arm}) の帯 = LB_127 + ({ctr:+.4f}) ± {hw:.4f}')
    d127['center_127_replay'] = dict(center=ctr7, D3_tt_raw=r7['band_vs_alpha_d']['D3_tt_raw'], lb=r7['band_vs_alpha_d']['lb'],
                                     note='p127_band0.compute を p127-c0 の再生 (まとめた β″_abs + 守り θ=1) に掛けた値 = p127-c0 の帯。PROP-127 の登録の帯 (NB の C2) とは C2 の作りが違う')
    d127['note'] = ('PROP-127 の LB は未着 (11-04 20:5x、Web 実行中)。中心_pair = 主の帯の中心 − 中心_127 (同じ式)、幅 = 腕の NB − β″_abs+守りの手元の再生の分子ごとの差と σ 2 つ、'
                    'τ_pair。center_direct = ρ × D3_tt (手元の実物どうし、全分子、守りの半分を分けない) は参照')
    res['desc_vs_p127'] = d127
    # ---- 感度
    S9c = S9[S9.lane.isin(['mm2a_0', 'mm2a_1', 'mm2a_2']) & (S9.layer == 'C1')].copy()
    hm = {}
    for l in ['mm2a_0', 'mm2a_1', 'mm2a_2']:
        F = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        hm.update({(l, m): h for m, h in Q.half_of(F).items()})
    S9c['h'] = [hm[(l, m)] for l, m in zip(S9c.lane, S9c.molecule_id)]
    ad_mm2a = S9c.base  # α_d の MM2-A は手元に無い → v5 で置く (記述、PROP-127 の sens と違う点は note)
    G_C1 = dict(n=int(len(S9c)), delta_minus_v5=float((S9c.dA - ad_mm2a).mean()),
                guard_minus_delta_read=float((S9c[S9c.h == 1].dAg - S9c[S9c.h == 1].dA).mean()))
    sens = {}
    for arm in ('d', 'g'):
        b = res['band_vs_alpha_d'][arm]; p_ca = b['parts']['delta_minus_ref_all']
        gp = p_gc if arm == 'g' else dict(C1_np=0.0, C2a=0.0, C2b=0.0, D3_tt=0.0)
        gc1 = G_C1['guard_minus_delta_read'] if arm == 'g' else 0.0
        ld = {k: p_ca[k] + gp[k] for k in ('C1_np', 'C2a', 'C2b')}
        grid = {}
        for w1 in (0.1, 0.2, 0.3, 0.5):
            for w2a in (0.1, 0.2, 0.3):
                w2b = 0.8 - w1 - w2a
                for r in (0.1, 0.35, 0.6, 1.0):
                    grid[f'C1={w1}|C2a={w2a}|C2b={round(w2b, 2)}|rho={r}'] = round(r * (w1 * ld['C1_np'] + w2a * ld['C2a'] + w2b * ld['C2b']), 5)
        sens[arm] = dict(x2a=RHO * (0.2 * ld['C1_np'] + 0.6 * ld['C2b']),
                         c1_mm2a_vs_v5=RHO * (0.2 * (G_C1['delta_minus_v5'] + gc1) + 0.3 * ld['C2a'] + 0.3 * ld['C2b']),
                         c2a_share_of_raw=float(0.3 * ld['C2a'] / b['D3_tt_raw']) if b['D3_tt_raw'] else None, layer_delta=ld, grid=grid)
    sens['G_C1_mm2a'] = G_C1
    sens['note'] = ('c1_mm2a_vs_v5: C1 を MM2-A (手元の再生) で読む。α_d の MM2-A は手元に無いので v5 で置く (α_d − v5 は jnp_c1 で −0.0015)。'
                    '格子は rules の band.sensitivity と同じ (C3 = 0.2 は差 0)')
    sens['guard_only'] = dict(center=RHO * p_gc['D3_tt'], mol_pub=RHO * p_gc['D3_tt'] * N)
    res['sens'] = sens
    res['fire'] = dict(J={l: float(J[l].fire.mean()) for l in J}, nb_moved_on_vs_off={ly: float(((x.nb_on - x.nb_off).abs() > 1e-9).mean()) for ly, x in Lc2.items()})
    res['sigma'] = dict(sigma_T4=SIG, note='Web の T4 の z の違い (手元に無い) の分子ごとの SD 0.026 [仮、PROP-121 の σ_GL を上側の代理]。NB の C2 は同じ run の差なので σ_GL は足さない (対 v5・対 PROP-127 は手元の再生との差なので 2 つ)')
    res['fixed'] = dict(rho=RHO, rho_range=[RHO_LO, RHO_HI], tau0=TAU0, tau_pair=TAU_PAIR, w=W, n_lb=N, alpha_j=ALPHA_J, theta=th)
    res['reading'] = dict(unexpected='予期せぬ = hidden の失敗 / smoke・R4 の不一致 / LB − 0.393 が band_vs_alpha_d.<腕>.delta の外 / 2 本の差が pair_g_minus_d.delta の外 (§3.5)',
                          resubmit='LB 1 本で再提出しない。最終 2 枠は論点 10 (LB のスコアが基本、拒否の条件に当たった層 = J-c1np・jnp_c1 を定性の材料として書き出す)',
                          unchanged='手元の行・θ・第 2 段の読みは p128-rule・p128-s1 のまま。この json は §3.5 の帯を数にするだけ')
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    s = lambda b: dict(center=round(b['center'], 4), hw=round(b['half_width'], 4), lb=[round(x, 3) for x in b.get('lb', b['delta'])],  # noqa: E731
                       raw=round(b['D3_tt_raw'], 4), se=round(b['se'], 4), tau=round(b['tau'], 4))
    print(json.dumps(dict(main={k: s(v) for k, v in res['band_vs_alpha_d'].items()}, pair=s(pg),
                          parts=dict(ca=res['band_vs_alpha_d']['d']['parts']['delta_minus_ref_all'], gc=p_gc),
                          v5={k: s(v) for k, v in res['desc_vs_v5'].items()},
                          bp={k: s(v) for k, v in res['desc_vs_beta_prime'].items() if k != 'note'},
                          p127={k: dict(center=round(v['center'], 4), hw=round(v['half_width'], 4), direct=round(v['center_direct'], 4)) for k, v in d127.items() if k in ('d', 'g')},
                          ctr127=round(ctr7, 4), nb_vs_replay=nb_vs_replay, n=res['n']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
