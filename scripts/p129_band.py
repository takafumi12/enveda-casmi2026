"""PROP-129 LB の帯 (submission-p129-rule の band、LB の前、.venv、CPU 数分)。式は rule.json band (smoke の前に凍結) のまま数にする (新しく選ばない)。
scripts/p128_band.py の band()・nb_lane・delta_j の写し。

  対   : Δ = LB(束+守り) − LB(δ+守り 0.372)、同じ public 124 分子・同じ上流 (p128g の NB の P129 のセルの前は同じ)
  中心 : ρ 0.35 (0.1〜0.6) × raw、raw = (束 − δ の全分子の D3_tt) + [(束+守り − 束) − (δ+守り − δ)] の読む半分の D3_tt
         D3_tt = 0.2·C1_np + 0.3·C2a + 0.3·C2b、C1_np = (J-c1np + J-c1x)/2。読む半分 = 正解の key の crc32 % 2 = 1 (θ は 0 の半分で選んだ)
  C2   : smoke の 5 lane (mb32 = C2a、e180_400・rest_0〜2 の C2b の分子) の同じ run の 4 list
         (p129/lists.json の on = 束+守り・off = 束、p128/lists.json の on = δ+守り・off = δ) を正解の metric key で採点 (25 本)
  C1   : J-c1np・J-c1x の手元の再生。束 = p129/pred の deltaLR 8 本の P[lane] → c129.agg (lambdarank) → guard θ 1.8128、
         δ = p128-c0 の text 8 本 (p128_band.delta_j、θ 1.954、p128-smoke の帯で p128-s1b と一致済みの同じ関数)
  SE   : 束+守り − δ+守り の分子ごとの差 (C1 = J の 2 panel、C2a = mb32、C2b) を層の重み (C1 0.2・C2a 0.3・C2b 0.3・C3 0.2 は差 0) で混ぜた SD と
         σ_T4 0.026 [仮] の二乗和 ÷ √124
  τ    : τ_pair 0.005 (主)。τ の式の幅 √(0.010² + (0.25·raw)² + (ρ·SE_ctr)²) も記述 (half_width_tau_main)
  帯   : 中心 ± √((1.96·SE)² + τ²)
前提: experiments/evidence/p129-smoke/identity.json の I1・I2・I3・I5・S5・T が全 run で通過、I4 が帯に使う 5 lane で通過
記述 (線は変えない): C2a を除く (D3_x2a)、jnp_c1 の手元 (NB の list = 手元の再生、I6 で動いた分子 0)
出力: experiments/evidence/submission-p129-rule/band.json (上書きしない、--force で)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129_band.py [--force]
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
SM = os.path.join(PR, 'p129/smoke')
EVS = os.path.join(ROOT, 'experiments/evidence/p129-smoke')
EVR = os.path.join(ROOT, 'experiments/evidence/submission-p129-rule')
OUT = os.path.join(EVR, 'band.json')
FEAT9 = os.path.join(PR, 'p129/feat')
LB_PARTNER = 0.372
TH_LR = 1.8128227180148817
TH_D = 1.9543314552835986
C2B_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
band, rr_of, MK, mk_fill = PB.band, PB.rr_of, PB.MK, PB.mk_fill
SIG, RHO = PB.SIG, PB.RHO


def prereq():
    d = json.load(open(os.path.join(EVS, 'identity.json')))
    R = d['runs']
    r = {k: all(bool(v[k]['pass_']) for v in R.values()) for k in ('I1', 'I5', 'T')}
    r.update({k: all(bool(v[f'{k}_pass']) for v in R.values()) for k in ('I2', 'I3')})
    r['S5'] = bool(d['S5']['fired'])
    r['I4_band_lanes'] = all(d['I4'][l]['pass_'] for l in ['mb32'] + C2B_LANES)
    r['I4_all'] = {k: bool(v.get('pass_')) for k, v in d['I4'].items()}
    r['ok'] = bool(all(r[k] for k in ('I1', 'I2', 'I3', 'I5', 'T', 'S5', 'I4_band_lanes')))
    return r


def nb_lane(lane, S1, half):
    Wd = os.path.join(SM, lane, 'kroot/kaggle/working')
    L9 = json.load(open(os.path.join(Wd, 'p129/lists.json')))
    L8 = json.load(open(os.path.join(Wd, 'p128/lists.json')))
    SB = PB.sub_lists(os.path.join(Wd, 'submission.csv'))
    tr = pd.read_parquet(os.path.join(json.load(open(os.path.join(SM, lane, 'run.json')))['comp'], 'truth.parquet'))
    mk_fill(tr.smiles.tolist() + [s for v in (L9['on'], L9['off'], L8['on'], L8['off'], SB) for x in v.values() for s in x])
    truth = {str(m): MK.get(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    assert all(v is not None for v in truth.values()), (lane, '正解の metric key が無い')
    pm = S1[S1.lane == lane].copy()
    assert len(pm) > 0, lane
    for nm, Lx in (('LRg', L9['on']), ('LR', L9['off']), ('Dg', L8['on']), ('D', L8['off']), ('sub', SB)):
        pm[nm] = pm.molecule_id.map(rr_of(Lx, truth))
    assert pm[['LRg', 'LR', 'Dg', 'D']].notna().all().all(), (lane, '欠けた分子')
    dsub = float((pm['sub'] - pm.LRg).abs().max())
    pm['h'] = pm.molecule_id.map(half[lane])
    assert pm.h.notna().all(), (lane, '半分の無い分子')
    # 記述: NB の束 (off) と手元の s1 の deltaLR、NB の δ (off) と s1 の delta の差 (分子数)
    mv = dict(LR_vs_s1=int(((pm.LR - pm.deltaLR).abs() > 1e-9).sum()), D_vs_s1=int(((pm.D - pm.delta).abs() > 1e-9).sum()))
    return pm, dsub, mv


def lr_j():
    """束のまとめた C の J の再生 (p129/pred の deltaLR 8 本、agg lambdarank、guard θ 1.8128)。p128_band.delta_j と同じ形の表"""
    out = {}
    P8 = [pickle.load(open(os.path.join(PR, 'p129/pred', f'deltaLR_s{sd}.pkl'), 'rb'))['P'] for sd in SEEDS]
    for l in ('j_c1np', 'j_c1x'):
        F = pd.read_parquet(os.path.join(FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
        F['molecule_id'] = F.molecule_id.astype(str)
        P = np.array([p[l] for p in P8]); assert P.shape[1] == len(F), l
        s, r = agg.agg_scores('lambdarank', F.molecule_id.values, P)
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
        mids = sorted(F.molecule_id.unique())
        Rt = c127.ranked_table(D, drop_nosmiles=True)
        Xg, info = c127.guard(Rt, TH_LR)

        def tpos(R):
            t = R[R.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
            return np.where((t >= 1) & (t <= 25), t, 0)
        out[l] = pd.DataFrame(dict(LR=Q.FT.rr(tpos(Rt)), LRg=Q.FT.rr(tpos(Xg)), fire_LR=info.fire.reindex(mids).fillna(False).astype(bool).values,
                                   h=[Q.half_of(F)[m] for m in mids]), index=mids)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    assert a.force or not os.path.exists(OUT), f'{OUT} は既にある (上書きしない)'
    rule = json.load(open(os.path.join(EVR, 'rule.json')))
    assert abs(float(rule['arm']['guard']['theta']) - TH_LR) < 1e-15 and abs(rule['partner']['lb'] - LB_PARTNER) < 1e-12
    pre = prereq()
    assert pre['ok'], ('[p129 band] smoke の identity が通っていない → 帯を作らない', pre)
    S1 = pd.read_parquet(os.path.join(PR, 'p129/s1_per_mol.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    half = {}
    for l in ['mb32'] + C2B_LANES:
        F = pd.read_parquet(os.path.join(FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        half[l] = Q.half_of(F)
    # ---- C1 (J)
    DJ, hJ = PB.delta_j(TH_D)
    LJ = lr_j()
    J = {}
    for l in DJ:
        x = DJ[l].rename(columns={'dA': 'D', 'dAg': 'Dg', 'fire': 'fire_D'}).join(LJ[l], how='inner')
        assert len(x) == len(DJ[l]) == len(LJ[l]), (l, 'J の分子が δ と束で違う')
        assert all(x.h.values == np.array([hJ[l][m] for m in x.index])), (l, '半分が δ と束で違う')
        J[l] = x
    # ---- C2 (NB)
    pm, dsub, mv = {}, {}, {}
    for l in ['mb32'] + C2B_LANES:
        pm[l], dsub[l], mv[l] = nb_lane(l, S1, half)
    assert max(dsub.values()) < 1e-12, ('submission ≠ 束+守りの list', dsub)
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert not c2b.duplicated(['molecule_id']).any() and len(c2b) > 1000, 'C2b の分子'
    Lc2 = {'C2a': c2a, 'C2b': c2b}

    def c1(a_, r_, hs=(0, 1)):
        return float(np.mean([(J[l][J[l].h.isin(hs)][a_] - J[l][J[l].h.isin(hs)][r_]).mean() for l in ('j_c1np', 'j_c1x')]))

    def c1_mol(a_, r_):
        return np.concatenate([(J[l][a_] - J[l][r_]).values for l in ('j_c1np', 'j_c1x')])

    def m2(ly, a_, r_, read=False):
        x = Lc2[ly]; x = x[x.h == 1] if read else x
        return float((x[a_] - x[r_]).mean())

    def parts(a_, r_, read=False, w2a=0.3):
        hs = (1,) if read else (0, 1)
        p = dict(C1_np=c1(a_, r_, hs), C2a=m2('C2a', a_, r_, read), C2b=m2('C2b', a_, r_, read))
        p['D3_tt'] = 0.2 * p['C1_np'] + w2a * p['C2a'] + 0.3 * p['C2b']
        return p

    p_main = parts('LR', 'D')                                   # 束 − δ (全分子)
    p_gLR = parts('LRg', 'LR', read=True); p_gD = parts('Dg', 'D', read=True)
    g_term = p_gLR['D3_tt'] - p_gD['D3_tt']                      # (束+守り − 束) − (δ+守り − δ) の読む半分
    raw = p_main['D3_tt'] + g_term
    lay = {'C1': c1_mol('LRg', 'Dg'), 'C2a': (c2a.LRg - c2a.Dg).values, 'C2b': (c2b.LRg - c2b.Dg).values}
    b = band(lay, dict(bundle_minus_delta_all=p_main, guard_LR_read=p_gLR, guard_D_read=p_gD, guard_term=g_term), raw, SIG ** 2, 'pair')
    b['lb'] = [LB_PARTNER + x for x in b['delta']]; b['lb_center'] = LB_PARTNER + b['center']
    b['lb_tau_main'] = [LB_PARTNER + b['center'] - b['half_width_tau_main'], LB_PARTNER + b['center'] + b['half_width_tau_main']]
    b['layer_mean_LRg_minus_Dg'] = {k: float(v.mean()) for k, v in lay.items()}
    b['direct_LRg_minus_Dg_all'] = parts('LRg', 'Dg')
    # ---- 記述: C2a を除く (重み 0、他は同じ)
    x2a = dict(main=parts('LR', 'D', w2a=0.0)['D3_tt'], gLR=parts('LRg', 'LR', read=True, w2a=0.0)['D3_tt'], gD=parts('Dg', 'D', read=True, w2a=0.0)['D3_tt'])
    x2a['raw'] = x2a['main'] + x2a['gLR'] - x2a['gD']; x2a['center'] = RHO * x2a['raw']
    # ---- 記述: 1 位の出入り (束+守り vs δ+守り、全分子)
    def flips(a_, r_, X):
        a1, r1 = (X[a_] == 1.0), (X[r_] == 1.0)
        return dict(n=int(len(X)), gained_top1=int((a1 & ~r1).sum()), lost_top1=int((~a1 & r1).sum()), moved=int(((X[a_] - X[r_]).abs() > 1e-9).sum()))
    fl = {'C2a': flips('LRg', 'Dg', c2a), 'C2b': flips('LRg', 'Dg', c2b), **{l: flips('LRg', 'Dg', J[l]) for l in J}}
    fire = {l: dict(LR=float(J[l].fire_LR.mean()), D=float(J[l].fire_D.mean())) for l in J}
    res = dict(prop='PROP-129', id='submission-p129-rule', stage='LB の帯 (smoke・identity の後・LB の前、rule.json band の式のまま)', prereq=pre,
               pair=rule['band']['pair'], theta=dict(LR=TH_LR, D=TH_D),
               src=dict(C2='data/processed/p129/smoke/<lane>/kroot/kaggle/working の p129/lists.json (on・off)・p128/lists.json (on・off)',
                        C1_LR='p129/pred の deltaLR 8 本 × p129/feat (agg lambdarank → guard θ_LR)', C1_D='p128_band.delta_j (p128/c0 の text 8 本、θ_D)'),
               n=dict(C2a=int(len(c2a)), C2b=int(len(c2b)), C2a_read=int((c2a.h == 1).sum()), C2b_read=int((c2b.h == 1).sum()),
                      j_c1np=int(len(J['j_c1np'])), j_c1x=int(len(J['j_c1x']))),
               identity=dict(sub_minus_on_max=dsub, nb_vs_s1_moved=mv,
                             nb_vs_s1_note='s1_per_mol の delta・deltaLR は seed ごとの RR の 8 本の平均 (まとめた C ではない) なので届く分子で値が違う (e180_400 は 49 分子とも reach True)。NB とまとめた C の再生の一致は identity.json の I6'),
               band=b, desc=dict(x2a=x2a, top1_flips=fl, fire_J=fire))
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p129 band]', json.dumps(dict(raw=raw, center=b['center'], hw=b['half_width'], delta=b['delta'], lb=b['lb'], lb_tau_main=b['lb_tau_main'],
                                         parts=dict(main=p_main['D3_tt'], g_term=g_term), x2a=x2a['raw'], nb_vs_s1=mv), default=float), flush=True)


if __name__ == '__main__':
    main()
