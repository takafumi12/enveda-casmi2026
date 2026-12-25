"""PROP-149 考察: LB の r = 0.217 の尤度を模擬の格子 (組 4 × κ 3 × λ 4、印の残り 1.0) で読む (記述だけ)。

入力: experiments/evidence/p149-smoke/resim_pooled.json の scen (線 r2 の模擬、P1 の r の平均と sd)。
r の分布を正規で近似し、組・κ・C1 の動きの有無を等しい重みで並べたときの λ ごとの尤度の割合と、
尤度で重みを付けた off・ROUTER の手元 D を出す。判定 (Z0) は線 r2 で済んでおり、これは判定を替えない。
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = ROOT / 'experiments/evidence/p149-smoke/resim_pooled.json'
out = ROOT / 'experiments/evidence/p149-lb2/lam_lik.json'
R_OBS, R_LO, R_HI = 0.217, 0.2157, 0.2182
d = json.loads(src.read_text())
sc = [s for s in d['scen'] if s['keep'] == 1.0 and not s['c1move']]
assert len(sc) == 4 * 3 * 4, len(sc)  # λ は 0・0.5・1・2 (1.5 は D の表だけ)

def lik(s, r):
    m, sd = s['P1']['mean'], s['P1']['sd']
    assert sd > 0
    return math.exp(-0.5 * ((r - m) / sd) ** 2) / sd

res = {'src': str(src.relative_to(ROOT)), 'r_obs': R_OBS, 'note': __doc__.strip(), 'by_mix': {}, 'pooled': {}}
for r in (R_OBS, R_LO, R_HI):
    tot = sum(lik(s, r) for s in sc)
    assert tot > 0
    by_lam = defaultdict(float); dof = drt = 0.0
    for s in sc:
        w = lik(s, r) / tot
        by_lam[s['lam']] += w; dof += w * s['D_off']; drt += w * s['D_router']
    res['pooled'][f'{r:.4f}'] = dict(lam_share={str(k): round(v, 3) for k, v in sorted(by_lam.items())},
                                     lam_mean=round(sum(k * v for k, v in by_lam.items()), 3),
                                     D_off_w=round(dof, 4), D_router_w=round(drt, 4))
for mix in sorted({s['mix'] for s in sc}):
    ss = [s for s in sc if s['mix'] == mix]
    tot = sum(lik(s, R_OBS) for s in ss)
    by_lam = defaultdict(float)
    for s in ss:
        by_lam[s['lam']] += lik(s, R_OBS) / tot
    r_lam0 = [round(s['P1']['mean'], 3) for s in ss if s['lam'] == 0.0]
    res['by_mix'][mix] = dict(lam_share={str(k): round(v, 3) for k, v in sorted(by_lam.items())},
                              lam_mean=round(sum(k * v for k, v in by_lam.items()), 3),
                              r_mean_lam0_kfac=r_lam0, rel_lik=round(tot, 2))
# 感度: 印の残り率 0.75・0.5 (C2 の印の率は timsTOF で測れていない、§6.1) と C1 も動く世界
res['sens'] = {}
for nm, keep, cm in (('keep0.75', 0.75, False), ('keep0.5', 0.5, False), ('keep1.0_c1move', 1.0, True)):
    ss = [s for s in d['scen'] if s['keep'] == keep and s['c1move'] == cm]
    if cm:
        ss = [s for s in d['scen'] if s['keep'] == keep and (s['c1move'] or s['lam'] == 0.0)]
    tot = sum(lik(s, R_OBS) for s in ss); assert tot > 0
    by_lam = defaultdict(float); dof = 0.0
    for s in ss:
        w = lik(s, R_OBS) / tot; by_lam[s['lam']] += w; dof += w * s['D_off']
    res['sens'][nm] = dict(n_scen=len(ss), lam_share={str(k): round(v, 3) for k, v in sorted(by_lam.items())}, D_off_w=round(dof, 4))
# r の帯 [0.2, 0.25) に平均が入る模擬 (§6.5 の「λ 0〜2 を全部含む」の内訳)
band = [s for s in d['scen'] if 0.2 <= s['P1']['mean'] < 0.25]
res['band_0.2_0.25'] = {f'keep{k}': sorted({s['lam'] for s in band if s['keep'] == k}) for k in (1.0, 0.75, 0.5)}
res['band_0.2_0.25_Doff_keep1'] = [min(s['D_off'] for s in band if s['keep'] == 1.0), max(s['D_off'] for s in band if s['keep'] == 1.0)]
# 写し方の感度 (考察レビュー R1): 線 r2 の模擬は NB の率を EV1 の印の無い分子に一様に写した (pooled)。
# 写さない (none = 登録時の線の模擬)・mm2a_1 だけの率でも同じ式で λ の尤度の割合と LR (λ0 対 λ1) を出す
res['sens_mapping'] = {}
# 考察レビュー 2 巡目 S7: near (帯ごとに測った q_on を帯ごとに当てる)・nearonly (閾値の近くだけに当てる端) も足す
# 考察レビュー 3 巡目 T1: near の遠くの率を Wilson 区間の両端に置いた near_flo・near_fhi も
for mode in ('none', 'pooled', 'mm2a_1', 'near', 'nearonly', 'near_flo', 'near_fhi'):
    dm = json.loads((ROOT / f'experiments/evidence/p149-smoke/resim_{mode}.json').read_text())
    assert dm['mode'] == mode
    ss = [s for s in dm['scen'] if s['keep'] == 1.0 and not s['c1move']]
    assert len(ss) == 4 * 3 * 4, (mode, len(ss))
    tot = sum(lik(s, R_OBS) for s in ss); assert tot > 0
    by_lam = defaultdict(float); dof = 0.0
    for s in ss:
        w = lik(s, R_OBS) / tot; by_lam[s['lam']] += w; dof += w * s['D_off']
    mid = {s['lam']: s for s in ss if s['mix'] == '中央' and s['kfac'] == 1.0}
    lr = lik(mid[0.0], R_OBS) / lik(mid[1.0], R_OBS)
    res['sens_mapping'][mode] = dict(cut_P1=round(dm['cuts']['P1'], 4), q_on=round(dm['resim_params']['q_on'], 4),
                                     flag_frac_ev1=round(dm['flag_frac_ev1']['base'] if mode == 'none' else sum(dm['flag_frac_ev1']['versions']) / len(dm['flag_frac_ev1']['versions']), 3),
                                     lam_share={str(k): round(v, 3) for k, v in sorted(by_lam.items())},
                                     lam_mean=round(sum(k * v for k, v in by_lam.items()), 3), D_off_w=round(dof, 4),
                                     mid_r_mean={str(k): round(v['P1']['mean'], 3) for k, v in sorted(mid.items())},
                                     LR_lam0_vs_lam1_mid_k1=round(lr, 2),
                                     # S1: λ ごとの尤度の点ごとの比 (最も合う λ を 1、組・κ の等しい重みで足した値)
                                     lik_rel_to_best={str(k): round(v / max(by_lam.values()), 3) for k, v in sorted(by_lam.items())},
                                     q_on_near=(round(dm['resim_params']['q_on_near'], 4) if 'q_on_near' in dm['resim_params'] else None),
                                     q_on_far=(round(dm['resim_params']['q_on_far'], 4) if 'q_on_far' in dm['resim_params'] else None))
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res['sens_mapping'], ensure_ascii=False, indent=1)); print(json.dumps(res['pooled'], ensure_ascii=False))
