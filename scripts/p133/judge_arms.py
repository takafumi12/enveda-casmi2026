"""PROP-133 段 2 の判定 (.venv、CPU)。凍結した experiments/evidence/p133-rule/rules.json の規則だけで、fit_arms.py が作った腕の予測を採点する。
fit_arms.py (走行中の chain が呼ぶ) は変えず、ここから import する。

  --stage judge   : EV1 の分子ごとの RR (腕ごと・seed ごと、casmi.metric の key で付け直した y) → 主 X − A′ の D_EV1 の paired 差・verdict、
                    梯子 A′ → C → D → D_T → X・対照・K-set の w・層・源・np-examples 241・EV1 の前駆体の 2 層・e1_sib の層・C1 の表 (論点 15)・
                    守り 3 つ (記録)・A′ − A・base_rule・c1_practice_rule・LB の腕の替え (r2〜r4)・τ の線 → evidence p133-s2/judge.json、
                    分子ごとの表 data/processed/p133/fit/judge/ev1_per_mol.parquet (git 外)
  --stage guard   : 守り (PROP-128 の形) を腕ごとに: 腕自身の H の OOF で θ の格子 (p134 guard の freeze と同じ式) と θ_sel (同じ選び方)、
                    EV1・守り 3 つの腕+守り − A′+守り、発火・上書き・C1 の戻しの数、H の OOF の層ごとの MRR → evidence p133-s2/guard.json
  --stage review1 : (考察レビュー 1 巡目) K-set の割り直し (K2_*) の w・2×2 と交互作用・正例の library の水準の軸・B − A′ の参照の帯・B_ctx0・
                    ③ の土台ごとの符号・源の CI・守りつきの土台の規則 → evidence p133-s2/review1.json (judge.json は変えない)
  --stage review2 : (考察レビュー 2 巡目) 守りつきの D_r3+g − A′+g の np-examples の C1・層ごとの床 (K2 の 2 回の RMS) と床で読む差の一覧・軸の
                    Spearman を 20 / 16 / 14 腕で → evidence p133-s2/review2.json
  --stage selftest: 作り物の腕 (A の予測の写し・正解の行を上げ下げした腕) で identity と判定の分岐を確かめる (腕の予測は読まない)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/judge_arms.py --stage judge|guard|selftest
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fit_arms as FA  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

F4, P, FT, D = FA.F4, FA.P, FA.FT, FA.D
PR = FA.PR
OUT, EV, RULES = FA.OUT, FA.EV, FA.RULES
W = F4.W                                  # D_EV1 の重み 0.2 / 0.3 / 0.3
LAY = ('C1', 'C2a', 'C2b')
NB, BSEED = F4.NB, F4.BSEED
TIE = 0.0022
EPS = 0.0073
TAU_LINE = 0.005
FARBAND = True                            # PROP-138: judge の出力に遠い帯の鍵 farband を足す (False で足す前と同じ出力)
T0 = time.time()

# 腕の役 (chain の 19 腕 + A′・Ar71・Ar50 と設計の腕の対応)。判定に使うのは main と rule (rules.json の規則が読む腕) だけ、他は記録
ROLE = {
    'A': 'baseline (δ@up1 の先頭 8 本を metric key で採点し直す、学び直さない)',
    'A_prime': 'main (相手)', 'X': 'main (主の腕・LB の腕の既定)',
    'C': 'ladder', 'D': 'ladder', 'D_T': 'ladder',
    'C_minus': 'rule (作り方の読みの主 D⁻ − C⁻、c1_practice_rule・r2)', 'D_minus': 'rule (同)',
    'C_a_minus': 'rule (K-set の w の主)', 'C_b_minus': 'rule (同)', 'C_a': 'record (K-set の w の併記)', 'C_b': 'record (同)',
    'B': 'record (少量での作り方)', 'B_s': 'record (同)', 'C_c1': 'record (C1 の正例だけ)', 'D_T_minus_c1': 'record (enveda-180 の C2b だけ)',
    'X_nH': 'record (木の数を H の valid で)', 'X_nA': 'record (木 = A の 191)', 'D_nC': 'record (D の木を C の数に)',
    'D_minus_nCm': 'record (D⁻ の木を C⁻ の数に)',
    'D_r3': 'lb (r3 で enveda-180 を抜いた替えの腕 = D + ③、判定の後に作った。rules.lb_arm.replace)', 'Ar71': 'fc のみ (判定に使わない)', 'Ar50': 'fc のみ (判定に使わない)',
}
LADDER = [('C', 'A_prime', '量'), ('D', 'C', '作り方'), ('D_T', 'D', 'enveda-180'), ('X', 'D_T', '③')]
PAIRS = [('X', 'A_prime'), ('A_prime', 'A'), ('D_minus', 'C_minus'), ('D', 'C'), ('B', 'A_prime'), ('B', 'B_s'), ('B_s', 'A_prime'),
         ('C_c1', 'A_prime'), ('C', 'C_c1'), ('D_T', 'D_T_minus_c1'), ('D_T_minus_c1', 'D'), ('C_a', 'C_b'), ('C_a_minus', 'C_b_minus'),
         ('X_nH', 'X'), ('X_nA', 'X'), ('D_nC', 'C'), ('D_minus_nCm', 'C_minus'), ('X_nH', 'A_prime'), ('X_nA', 'A_prime'),
         ('D_T', 'A_prime'), ('D', 'A_prime'), ('D_r3', 'A_prime'), ('D_r3', 'D')]
PAIRS = [(a, b) for a, b, _ in LADDER] + [x for x in PAIRS if x not in [(a, b) for a, b, _ in LADDER]]


def log(*a):
    print(f'[p133 judge {time.time() - T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- 分子の枠と層
def ev1_frame_ext():
    """EV1 1,571 分子の枠 (F4.ev1_frame) に前駆体の 2 層 (near)・e1_sib・C1 の表の 3 軸を足す"""
    import roles as RO   # scripts/p134/roles.py (WK)
    E = F4.ev1_frame()
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'group_id'])
    M['molecule_id'] = M.molecule_id.astype(str)
    E = E.merge(M, on='molecule_id', how='left', validate='1:1')
    K = pd.read_parquet(os.path.join(PR, 'p133/k5/ev1_ppm.parquet'))
    K.index = K.index.astype(str)
    assert set(E.molecule_id) <= set(K.index), 'ev1_ppm に居ない EV1 の分子'
    E['near'] = K.near.reindex(E.molecule_id).values.astype(bool)
    S = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'e1_sib'])
    sib = dict(zip(S.group_id, S.e1_sib))
    E['e1_sib'] = [('sib' if sib.get(g) is True else 'nosib') for g in E.group_id]
    # C1 の表: 前段が学んだ写しでない行の数・問いと同じ library の行を学んだか・参照の本数 (h_c1 の写しでない別の library の参照 n_nc_other)
    sp = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/spectra.parquet'), columns=['group_id', 'library', 'excl'])
    r95 = pd.read_parquet(os.path.join(RO.WK, 'r95.parquet'))
    r95 = r95[r95.pool.isin(['ev1', 'npex'])].drop_duplicates('group_id').set_index('group_id')
    c1 = E[E.layer == 'C1']
    gids = set(c1.group_id)
    x = sp[sp.group_id.isin(gids)]
    pos = x.index.values
    assert (sp.index.values == np.arange(len(sp))).all()
    qlib = x[x.excl == 'query'].groupby('group_id').library.agg(lambda v: set(v))
    lr = x[x.excl == ''].copy()
    cp = {g: set(int(v) for v in r95.copy_rows[g]) if g in r95.index else set() for g in gids}
    lr['copy'] = [int(i) in cp[g] for i, g in zip(lr.index.values, lr.group_id)]
    lr = lr[~lr['copy']]
    lr['same'] = [lib in qlib.get(g, set()) for g, lib in zip(lr.group_id, lr.library)]
    n_learn = lr.groupby('group_id').size()
    n_same = lr[lr.same].groupby('group_id').size()
    E['c1_learn'] = ''; E['c1_samelib'] = ''; E['c1_ref'] = ''
    mk = (E.layer == 'C1').values
    nl = n_learn.reindex(E.group_id[mk]).fillna(0).values
    ns = n_same.reindex(E.group_id[mk]).fillna(0).values
    nr = np.array([float(r95.n_nc_other[g]) if g in r95.index else np.nan for g in E.group_id[mk]])
    E.loc[mk, 'c1_learn'] = np.where(nl > 10, 'learn>10', 'learn<=10')
    E.loc[mk, 'c1_samelib'] = np.where(ns > 0, 'same>=1', 'same=0')
    E.loc[mk, 'c1_ref'] = np.where(np.isnan(nr), 'ref?', np.where(nr <= 10, 'ref<=10', np.where(nr <= 100, 'ref11-100', 'ref>100')))
    E.attrs['c1_axes'] = dict(n_c1=int(mk.sum()), n_no_r95=int(np.isnan(nr).sum()), n_learn_q50=float(np.median(nl)),
                              n_ref_q50=float(np.nanmedian(nr)), n_pos_rows=int(len(pos)))
    return E


# ---------------------------------------------------------------- 腕の分子ごとの RR
def per_ev1_from_pred(E, LY, pred_ev1, use_y='mk'):
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=['molecule_id', 'key', 'mkey', 'A_a_rank', 'y'])
    F['molecule_id'] = F.molecule_id.astype(str)
    if use_y == 'mk':
        F['y'] = LY['ev1']
    per = []
    for sd in sorted(pred_ev1):
        r = FT.ranks(F, pred_ev1[sd][0])
        per.append(FT.rr(pd.Series(r).reindex(E.molecule_id).fillna(0).values))
    return np.array(per)


def per_guard_from_pred(G, LY, pred):
    """守り 3 つの分子 (F4.guard_frame の行) の RR (seed ごと)"""
    FL = {}
    for l in sorted(set(G.new_lane)):
        F = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'A_a_rank'])
        F['molecule_id'] = F.molecule_id.astype(str); F['y'] = LY[l]
        FL[l] = F
    seeds = sorted(pred['ev1'])
    out = np.zeros((len(seeds), len(G)))
    for i, sd in enumerate(seeds):
        for l, F in FL.items():
            r = FT.ranks(F, pred[l][sd][0])
            mk = (G.new_lane == l).values
            out[i, mk] = FT.rr(pd.Series(r).reindex(G.molecule_id[mk]).fillna(0).values)
    return out


def a_pred(feats):
    """A = δ@up1 の先頭 8 本 (学び直さない) の lane ごとの (確率, raw)"""
    import lightgbm as lgb
    FL = FA.lane_frames(feats)
    pred = {l: {} for l in FL}
    for sd in FA.SEEDS8:
        b = lgb.Booster(model_file=os.path.join(PR, 'p134/fit/models', f'delta_up1_s{sd}.txt'))
        assert b.current_iteration() == FA.FIT_RULE['n_trees']
        for l, F in FL.items():
            pred[l][sd] = (b.predict(F[feats]), b.predict(F[feats], raw_score=True))
    return pred


# ---------------------------------------------------------------- 対の差
def d_ev1_vec(per, lay):
    return np.array([sum(W[c] * per[k][lay == c].mean() for c in W) for k in range(len(per))])


def pair(E, PER, a, b, mask=None, cells=LAY):
    """腕 a − 腕 b (分子ごとの RR の 8 seed 平均どうし)。層ごとに塊の paired bootstrap (judge.boot_cell_v119) と τ (両腕の seed の SD / √8 の
    二乗和の平方根) で hi_s。3 層が揃えば D_EV1 も (層ごとに独立に引いて足す、d3_v119)"""
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    mk = np.ones(len(E), bool) if mask is None else np.asarray(mask, bool)
    Es = E[mk].reset_index(drop=True)
    pa, pb = PER[a][:, mk], PER[b][:, mk]
    Es = Es.assign(_d=pa.mean(0) - pb.mean(0))
    lay = Es.layer.values
    out, reps = {}, {}
    for c in cells:
        if not (lay == c).any():
            continue
        bb, s = J.boot_cell_v119(Es, c, '_d', F4.CELLS_EV1, NB, BSEED, MP.Boot)
        ta = float(np.std([pa[k][lay == c].mean() for k in range(len(pa))], ddof=1) / np.sqrt(len(pa)))
        tb = float(np.std([pb[k][lay == c].mean() for k in range(len(pb))], ddof=1) / np.sqrt(len(pb)))
        sm = J.summ_v117(s['d'], bb, tau=float(np.hypot(ta, tb)))
        out[c] = dict(n=s['n'], n_cl=s.get('n_cl', 0), touched=s['touched'], **sm, tau=float(np.hypot(ta, tb)),
                      lvl_a=float(pa.mean(0)[lay == c].mean()), lvl_b=float(pb.mean(0)[lay == c].mean()))
        reps[c] = bb
    if all(c in reps for c in W):
        Db = J.d3_v119(reps, W)
        pt = float(sum(W[c] * out[c]['pt'] for c in W))
        ta = float(d_ev1_vec(pa, lay).std(ddof=1) / np.sqrt(len(pa))); tb = float(d_ev1_vec(pb, lay).std(ddof=1) / np.sqrt(len(pb)))
        out['D_EV1'] = dict(**J.summ_v117(pt, Db, tau=float(np.hypot(ta, tb))), tau=float(np.hypot(ta, tb)), tau_a=ta, tau_b=tb,
                            lvl_a=float(d_ev1_vec(pa, lay).mean()), lvl_b=float(d_ev1_vec(pb, lay).mean()))
    return out


def sub_pt(E, PER, a, b, mk):
    mk = np.asarray(mk, bool)
    return float((PER[a][:, mk].mean(0) - PER[b][:, mk].mean(0)).mean()) if mk.any() else None


def verdict_of(d):
    """rules.score.verdict: positive = hi_s の CI が 0 を含まず ∧ 点 ≥ 0.0022 / rejected = 上端 < 0 / tie = それ以外"""
    if d['lo_s'] > 0 and d['pt'] >= TIE:
        return 'positive'
    if d['hi_s'] < 0:
        return 'rejected'
    return 'tie'


def base_rule(pr):
    """rules.base_rule: LB の腕 − A′ の D_EV1 の点 > 0 ∧ 層のどれも hi_s の上端 < 0 でない ∧ 各層の点 > −0.0073"""
    c = dict(pt_pos=pr['D_EV1']['pt'] > 0, no_layer_hi_neg=all(pr[l]['hi_s'] >= 0 for l in LAY), layer_pt_gt_eps=all(pr[l]['pt'] > -EPS for l in LAY))
    return dict(**c, switch=all(c.values()))


def c1_practice(dmc, npx, w):
    """rules.c1_practice_rule。dmc = EV1.C1 全体の D⁻ − C⁻ の点、npx = np-examples の側の点、w = K-set の幅"""
    if dmc >= 0:
        return dict(choice='問いだけ', branch='点 ≥ 0')
    if dmc >= -2 * w:
        return dict(choice='問いだけ', branch='点 < 0 だが ≥ −2w')
    if npx >= 0:
        return dict(choice='問いだけ', branch='点 < −2w だが np-examples の側 ≥ 0 (第 2 段の材料に書く)')
    return dict(choice='構造ごと', branch='点 < −2w ∧ np-examples の側 < 0')


def lb_arm(J_):
    """rules.lb_arm.replace を順に当てる。替えた腕が未作成なら needs_build に書く (司令へ)"""
    steps, arm, needs = [], 'X', []
    r2 = J_['pairs']['D_minus-C_minus']
    c_r2 = (r2['D_EV1']['hi_s'] < 0) and (r2['C1']['pt'] < -2 * J_['kset']['w']) and (J_['npex']['D_minus-C_minus']['C1']['pt'] < 0)
    steps.append(dict(rule='r2', fire=bool(c_r2)))
    if c_r2:
        needs.append('X の C1 を構造ごとの側に (C の C1 + enveda-180 + ③)')
    r3n = J_['npex']['D_T-D']['C1']['hi_s']; r3d = J_['pairs']['D_T-D']['D_EV1']['hi_s']
    c_r3 = (r3n < 0) or (r3d < 0)
    steps.append(dict(rule='r3', fire=bool(c_r3), npex_hi_s=r3n, D_EV1_hi_s=r3d))
    r4n = J_['npex']['X-D_T']['C1']['hi_s']
    c_r4 = r4n < 0
    steps.append(dict(rule='r4', fire=bool(c_r4), npex_hi_s=r4n))
    if not c_r2:
        if c_r3 and c_r4:
            arm = 'D'
        elif c_r3:
            arm = 'D_r3' if 'D_r3' in J_['_arms'] else 'D+r3 (未作成)'
            if arm != 'D_r3':
                needs.append('D + ③ (enveda-180 を抜き ③ を残す)')
        elif c_r4:
            arm = 'D_T'
    else:
        arm = 'X(C1 構造ごと) (未作成)'
    return dict(steps=steps, arm=arm, needs_build=needs)


# ---------------------------------------------------------------- judge の本体 (selftest からも呼ぶ)
def judge_core(E, PER, G=None, PERG=None):
    lay = E.layer.values
    R = dict(roles={a: ROLE.get(a, '?') for a in PER}, _arms=sorted(PER))
    # τ (腕ごと)
    R['tau'] = {a: float(d_ev1_vec(PER[a], lay).std(ddof=1) / np.sqrt(len(PER[a]))) for a in PER}
    R['tau_over_line'] = sorted(a for a, t in R['tau'].items() if t > TAU_LINE)
    R['level'] = {a: dict(D_EV1=float(d_ev1_vec(PER[a], lay).mean()), **{c: float(PER[a].mean(0)[lay == c].mean()) for c in LAY}) for a in PER}
    # 対
    R['pairs'] = {f'{a}-{b}': pair(E, PER, a, b) for a, b in PAIRS if a in PER and b in PER}
    main = R['pairs']['X-A_prime']
    R['verdict'] = verdict_of(main['D_EV1'])
    R['main'] = dict(pair='X − A′', D_EV1=main['D_EV1'], layers={c: main[c] for c in LAY})
    # 梯子 (和の恒等式を確かめる)
    lad = {f'{a}-{b}': dict(step=s, **{k: R['pairs'][f'{a}-{b}'][k]['pt'] for k in ('D_EV1',) + LAY}) for a, b, s in LADDER}
    ssum = sum(v['D_EV1'] for v in lad.values())
    assert abs(ssum - main['D_EV1']['pt']) < 1e-9, ('梯子の和が X − A′ と違う', ssum, main['D_EV1']['pt'])
    R['ladder'] = dict(steps=lad, sum=ssum)
    # 源・前駆体の 2 層・e1_sib・np-examples 241
    src = {}
    for (ly, s), g in E.groupby(['layer', 'source']):
        mk = (E.layer == ly).values & (E.source == s).values
        src[f'{ly}|{s}'] = {k: pair(E, PER, a, b, mask=mk, cells=(ly,))[ly] for k, (a, b) in
                           {'X-A_prime': ('X', 'A_prime'), 'D_minus-C_minus': ('D_minus', 'C_minus'), 'D-C': ('D', 'C')}.items() if a in PER}
    R['by_source'] = src
    npx = ((E.layer == 'C1') & (E.source == 'np_examples')).values
    R['npex'] = {f'{a}-{b}': pair(E, PER, a, b, mask=npx, cells=('C1',)) for a, b in
                 [('X', 'A_prime'), ('D_minus', 'C_minus'), ('D', 'C'), ('D_T', 'D'), ('X', 'D_T'), ('B', 'B_s'), ('D_T', 'D_T_minus_c1'),
                  ('D_T_minus_c1', 'D'), ('C', 'A_prime'), ('C_c1', 'A_prime'), ('D_r3', 'A_prime')] if a in PER and b in PER}
    R['npex']['n_mol'] = int(npx.sum()); R['npex']['n_cl'] = int(E.cl[npx].nunique())
    unused = ((E.layer == 'C1') & (E.source != 'np_examples')).values
    R['unused_c1'] = {f'{a}-{b}': pair(E, PER, a, b, mask=unused, cells=('C1',)) for a, b in [('X', 'A_prime'), ('D_minus', 'C_minus'), ('D', 'C')]
                      if a in PER and b in PER}
    R['near'] = {}
    for nm, mk in (('near', E.near.values), ('measured', ~E.near.values)):
        R['near'][nm] = dict(n={c: int((mk & (lay == c)).sum()) for c in LAY},
                             **{f'{a}-{b}': {c: v['pt'] for c, v in pair(E, PER, a, b, mask=mk).items() if c in LAY or c == 'D_EV1'}
                                for a, b in [('X', 'A_prime')] + [(x, y) for x, y, _ in LADDER] if a in PER and b in PER})
    R['e1_sib'] = {nm: dict(n={c: int(((E.e1_sib == nm).values & (lay == c)).sum()) for c in LAY},
                            **{c: v['pt'] for c, v in pair(E, PER, 'X', 'A_prime', mask=(E.e1_sib == nm).values).items()})
                   for nm in ('sib', 'nosib')}
    # K-set の w (EV1.C1 全体)
    w_main = abs(R['pairs']['C_a_minus-C_b_minus']['C1']['pt']) / np.sqrt(2) if 'C_a_minus-C_b_minus' in R['pairs'] else np.nan
    w_sub = abs(R['pairs']['C_a-C_b']['C1']['pt']) / np.sqrt(2) if 'C_a-C_b' in R['pairs'] else np.nan
    R['kset'] = dict(w=float(w_main), w_Ca_Cb=float(w_sub), rule='w = |C_a⁻ − C_b⁻| / √2 (EV1.C1 全体)')
    dmc = R['pairs']['D_minus-C_minus']
    R['making'] = dict(D_minus_C_minus_C1=dmc['C1']['pt'], gt_2w=bool(dmc['C1']['pt'] > 2 * w_main),
                       D_C_C1=R['pairs']['D-C']['C1']['pt'], overlap_part=R['pairs']['D-C']['C1']['pt'] - dmc['C1']['pt'],
                       npex_D_minus_C_minus=R['npex']['D_minus-C_minus']['C1']['pt'])
    R['c1_practice_rule'] = c1_practice(dmc['C1']['pt'], R['npex']['D_minus-C_minus']['C1']['pt'], w_main)
    # LB の腕・土台
    R['lb_arm'] = lb_arm(R)
    lbname = R['lb_arm']['arm']
    R['base_rule'] = dict(arm=lbname, **(base_rule(R['pairs'][f'{lbname}-A_prime']) if f'{lbname}-A_prime' in R['pairs'] else dict(switch=None, note='腕が未作成')))
    if lbname in PER and lbname != 'X':
        R['lb_arm']['D_EV1_vs_A_prime'] = R['pairs'][f'{lbname}-A_prime']['D_EV1']
    # C1 の表 (論点 15)
    tab = {}
    c1 = (lay == 'C1')
    for keys, g in E[c1].groupby(['source', 'c1_learn', 'c1_samelib', 'c1_ref']):
        mk = c1 & (E.source == keys[0]).values & (E.c1_learn == keys[1]).values & (E.c1_samelib == keys[2]).values & (E.c1_ref == keys[3]).values
        row = dict(n=int(mk.sum()))
        for a, b in [('X', 'A_prime'), ('D_minus', 'C_minus'), ('B', 'B_s')]:
            if a in PER and b in PER:
                row[f'{a}-{b}'] = float((PER[a][:, mk].mean(0) - PER[b][:, mk].mean(0)).mean())
        tab['|'.join(keys)] = row
    R['c1_table'] = tab
    R['c1_table_main_cells'] = {f'{a}-{b}|{s}': pair(E, PER, a, b, mask=c1 & (E.c1_samelib == 'same=0').values & (E.source == s).values, cells=('C1',)).get('C1')
                                for a, b in [('D_minus', 'C_minus'), ('B', 'B_s')] for s in ('np_examples', 'dev_np_c1') if a in PER and b in PER}
    # 機序の予言の照合 (§3.3)
    P_ = R['pairs']
    if all(k in P_ for k in ('C-A_prime', 'D_minus-C_minus')):
        R['mechanism'] = dict(
            a_quantity_gain_in_C2=dict(C2a=P_['C-A_prime']['C2a']['pt'], C2b=P_['C-A_prime']['C2b']['pt'], C1=P_['C-A_prime']['C1']['pt'],
                                       hit=bool(P_['C-A_prime']['C2a']['pt'] > 0 and P_['C-A_prime']['C2b']['pt'] > 0 and P_['C-A_prime']['C1']['pt'] <= 0.005)),
            b_making_in_C1=dict(C1=P_['D_minus-C_minus']['C1']['pt'],
                                learn_gt10=sub_pt(E, PER, 'D_minus', 'C_minus', c1 & (E.c1_learn == 'learn>10').values),
                                learn_le10=sub_pt(E, PER, 'D_minus', 'C_minus', c1 & (E.c1_learn == 'learn<=10').values),
                                n_gt10=int((c1 & (E.c1_learn == 'learn>10').values).sum())),
            c_e180_npex=R['npex'].get('D_T-D', {}).get('C1', {}).get('pt'),
            d_r3_npex=R['npex'].get('X-D_T', {}).get('C1', {}).get('pt'),
            d_r3_near=R['near']['near'].get('X-D_T', {}).get('D_EV1'))
        m = R['mechanism']
        bm_ = m['b_making_in_C1']
        bm_['hit'] = bool(bm_['C1'] > 0 and None not in (bm_['learn_gt10'], bm_['learn_le10']) and bm_['learn_gt10'] > bm_['learn_le10'])
        m['c_hit'] = None if m['c_e180_npex'] is None else bool(m['c_e180_npex'] >= 0)
        m['d_hit'] = None if m['d_r3_npex'] is None else bool(m['d_r3_npex'] >= 0 and (m['d_r3_near'] or 0) <= 0)
    # 守り 3 つ (記録)
    if G is not None:
        import p119_score as PS
        Gx = G.copy()
        R['guards3'] = {}
        for a, b in [('X', 'A_prime'), ('A_prime', 'A'), ('D_minus', 'C_minus'), ('C', 'A_prime')]:
            if a in PERG and b in PERG:
                Gx['_a'] = PERG[a].mean(0); Gx['_b'] = PERG[b].mean(0)
                c = PS.contrast(Gx, '_a', '_b'); c.pop('grid27', None)
                R['guards3'][f'{a}-{b}'] = {k: c[k] for k in ('C1', 'C2a', 'C2b', 'C3', 'D3') if k in c}
        R['guards3_by_lane'] = {f'{a}': {l: float(PERG[a].mean(0)[(Gx.lane == l).values].mean()) for l in sorted(set(Gx.lane))} for a in PERG}
    if FARBAND:
        R['farband'] = farband_block(E, PER, R)   # PROP-138: 足すだけ (既存の鍵の値は替えない、p138-s1 の T5)
    return R


def farband_block(E, PER, R):
    """遠い帯の併記 (PROP-138、評価プロトコル §4.0.3)。主の対 X − A′ と LB の腕 − A′ の D_far・C2 の層ごとの 2 帯 (5 帯は CLI だけ)"""
    import casmi.farband as FB
    tc = FB.load_tc(E.molecule_id).tc_up.values
    out = {}
    for a, b in [('X', 'A_prime'), (R.get('lb_arm', {}).get('arm'), 'A_prime')]:
        key = f'{a}-{b}'
        if a not in PER or b not in PER or key in out:
            continue
        X = E[['molecule_id', 'layer', 'cl']].assign(_a=PER[a].mean(0), _b=PER[b].mean(0))
        v = verdict_of(R['pairs'][key]['D_EV1']) if key in R['pairs'] else None
        r = FB.band_contrast(X, '_a', '_b', tc=tc, d_ev1_verdict=v, seeds=(PER[a], PER[b]))
        r.pop('bands5')
        r['pair'] = key
        r['summary'] = FB.summary_line(r)
        out[key] = r
    return out


# ---------------------------------------------------------------- stages
def load_inputs():
    LY = pickle.load(open(os.path.join(OUT, 'lanes_ymk.pkl'), 'rb'))
    E = ev1_frame_ext()
    G = F4.guard_frame()
    return LY, E, G


def stage_judge():
    pj = os.path.join(EV, 'judge.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    assert os.path.exists(os.path.join(ROOT, 'experiments/evidence/p133-rule/forecast_p3.json')), 'forecast_p3.json が無い (腕の差の前の登録)'
    feats, _ = FA.feats_mono()
    LY, E, G = load_inputs()
    arms = [a for a in ROLE if a not in ('A', 'Ar71', 'Ar50')]
    if not os.path.exists(os.path.join(OUT, 'arms', 'D_r3', 'pred.pkl')):
        arms.remove('D_r3')   # 替えの腕は判定の後に作る (r3 が発火したとき)
    miss = [a for a in arms if not os.path.exists(os.path.join(OUT, 'arms', a, 'pred.pkl'))]
    assert not miss, ('予測の無い腕', miss)
    PER, PERG, TREES = {}, {}, {}
    pa = a_pred(feats)
    PER['A'] = per_ev1_from_pred(E, LY, pa['ev1'])
    PERG['A'] = per_guard_from_pred(G, LY, pa)
    # identity: A を付け直す前の y で採点すると p134-base の分子ごとの RR (d8) と同じ
    a_old = per_ev1_from_pred(E, LY, pa['ev1'], use_y='orig').mean(0)
    ref = pd.read_parquet(os.path.join(PR, 'p134/fit/pred/ev1_per_mol.parquet')).set_index('molecule_id').d8.reindex(E.molecule_id).values
    idA = dict(max_abs=float(np.abs(a_old - ref).max()), n_mol=int(len(ref)))
    assert idA['max_abs'] < 1e-12, ('A の採点し直しが p134-base と違う', idA)
    log('identity A = p134-base', idA)
    for a in arms:
        pr = pickle.load(open(os.path.join(OUT, 'arms', a, 'pred.pkl'), 'rb'))
        assert pr['seeds'] == FA.SEEDS8, (a, pr['seeds'])
        PER[a] = per_ev1_from_pred(E, LY, pr['pred']['ev1'])
        PERG[a] = per_guard_from_pred(G, LY, pr['pred'])
        r = json.load(open(os.path.join(EV, 'arms', f'{a}.json')))
        TREES[a] = dict(n=r['n_trees'], by_fold=r['n_trees_by_fold'], n_q=r['summary']['n_q'], by_layer=r['summary']['by_layer'])
        assert (PER[a].mean(0) > 0).any(), (a, 'EV1 の RR が全 0 (配線)')
        log('腕', a, 'trees', r['n_trees'])
    R = judge_core(E, PER, G, PERG)
    R.update(prop='PROP-133', stage='段 2 判定 (p133-s2)', rules='experiments/evidence/p133-rule/rules.json (凍結)', identity_A=idA, trees=TREES,
             trees_A=dict(n=FA.FIT_RULE['n_trees'], by_fold=FA.FIT_RULE['n_trees_by_fold']), c1_axes=E.attrs.get('c1_axes'),
             forecast=json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-rule/forecast.json'))).get('predictions'),
             forecast_p3=json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-rule/forecast_p3.json'))).get('p_gt_2w'))
    os.makedirs(os.path.join(OUT, 'judge'), exist_ok=True)
    pm = E[['molecule_id', 'layer', 'source', 'cl', 'near', 'e1_sib', 'c1_learn', 'c1_samelib', 'c1_ref']].copy()
    for a in PER:
        pm[a] = PER[a].mean(0)
    pm.to_parquet(os.path.join(OUT, 'judge', 'ev1_per_mol.parquet'), index=False)
    json.dump(R, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    m = R['main']['D_EV1']
    log('verdict', R['verdict'], f"X − A′ {m['pt']:+.4f} [{m['lo_s']:+.4f}, {m['hi_s']:+.4f}]", 'LB の腕', R['lb_arm']['arm'], '土台', R['base_rule'].get('switch'),
        'C1 の作り方', R['c1_practice_rule']['choice'], 'τ の線', R['tau_over_line'])


# ---------------------------------------------------------------- guard
def stage_guard():
    import guard as GD   # scripts/p134/guard.py
    from c127 import guard as CG  # noqa: F401  (import の確かめ)
    pg = os.path.join(os.environ.get('P133J_EV', EV), 'guard.json')
    assert not os.path.exists(pg), f'{pg} は書き済み (上書きしない)'
    LY, E, G = load_inputs()
    TL = ['0', 'q25', 'q50', 'q75', 'q90', 'inf']
    # H (e1 を付けた δ@up1 の表) と y の付け直し
    X, base, cnt = GD.h_x()
    TT = pd.read_parquet(os.path.join(OUT, 'train.parquet'), columns=['qid', 'key', 'kind', 'y_mk'])
    th = TT[TT.kind == 'H']
    ym = dict(zip(zip(th.qid, th.key), th.y_mk))
    inT = np.array([(q, k) in ym for q, k in zip(X.qid, X.key)])
    X = X.copy(); X['y'] = [bool(ym.get((q, k), False)) for q, k in zip(X.qid, X.key)]
    # lane (e1 を付ける)
    FL = {}
    for l in FA.LANES:
        F = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        F = GD.attach_e1(F, l); F['y'] = LY[l]
        FL[l] = F
    # B・B_s は H の C1 を替えた腕で OOF に H の C1 が無く、D_H (3 層) が定まらないので守りを掛けない (記録の腕)
    arms = [a for a in ('A_prime', 'X', 'C', 'D', 'D_T', 'C_minus', 'D_minus', 'C_c1', 'D_T_minus_c1', 'D_r3')
            if os.path.exists(os.path.join(OUT, 'arms', a, 'oof.pkl'))]
    if os.environ.get('P133J_ARMS'):   # 試し: 腕を絞る (出力は P133J_EV へ)
        arms = [a for a in arms if a in os.environ['P133J_ARMS'].split(',')]
    assert 'A_prime' in arms, 'A′ の OOF が無い'
    res = dict(prop='PROP-133', stage='段 2 守り (腕ごとに θ を選び直す)', rule=RULES['guard'], arms={},
               skipped=dict(B='H の C1 が OOF に無い (D_H が定まらない)', B_s='同'))
    PERg, PER0 = {}, {}
    ke = list(E.molecule_id)
    gkeys = list(zip(G.new_lane, G.molecule_id))
    for a in arms:
        o = pickle.load(open(os.path.join(OUT, 'arms', a, 'oof.pkl'), 'rb'))
        rows = np.full(len(X), False)
        ix = {(q, k): i for i, (q, k) in enumerate(zip(X.qid, X.key)) if inT[i]}
        assert len(ix) == int(inT.sum()), (a, 'H の表に同じ (qid, key) が 2 行')
        pos_ = np.array([ix[(q, k)] for q, k in zip(o['qid'], o['key'])])
        assert len(set(pos_)) == len(pos_)
        rows[pos_] = True
        oofd = {}
        for sd, (p_, r_) in o['oof'].items():
            pp = np.full(len(X), np.nan); rr_ = np.full(len(X), np.nan)
            pp[pos_] = p_; rr_[pos_] = r_
            oofd[sd] = (pp, rr_)
        bm = pd.Series(rows, index=X.index)
        pm = np.nanmean([oofd[sd][0] for sd in oofd], 0); rm = np.nanmean([oofd[sd][1] for sd in oofd], 0)
        _, info = D.ranked_oof(X, bm, pm, rm)
        g = info.gap[(info.e_pos >= 2) & info.gap.notna()]
        grid = [0.0] + [float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75, 0.9)] + [float('inf')]
        hv = D.half_of(X[bm])
        cur, _ = GD.curve_h(X, bm, oofd, sorted(oofd), grid, hv)
        ch = [cur[i]['choose']['D_H'] for i in range(len(grid))]
        isel = next(i for i in range(len(grid)) if ch[i] >= max(ch) - 1e-12)
        rd = cur[isel]['read']['D_H']
        outcome = ('θ_sel = 0 (守り off)' if isel == 0 else 'θ_sel ≠ 0 ∧ 読む半分 > 0' if rd > 0 else '外れ: 読む半分 ≤ 0 (θ は替えず記述、司令へ)')
        # H の OOF の層ごとの MRR (θ = 0)
        hq = {}
        for sd in sorted(oofd):
            s_ = P.qrr(X, pd.Series(oofd[sd][0], index=X.index), bm)
            hq[sd] = s_
        lq = X[bm].drop_duplicates('qid').set_index('qid').layer
        hoof = {ly: float(np.mean([hq[sd][lq.index[lq == ly]].mean() for sd in hq])) for ly in LAY}
        # 予測に守り
        pr = pickle.load(open(os.path.join(OUT, 'arms', a, 'pred.pkl'), 'rb'))['pred']
        GP, GF = {}, {}
        for sd in FA.SEEDS8:
            for l, F in FL.items():
                p_, r_ = pr[l][sd]
                mids, pos, fire = GD.guard_pos_ids(F.molecule_id.values, F, p_, r_, [0.0, grid[isel]])
                GP[(0, sd, l)] = dict(zip(mids, pos[0])); GP[(1, sd, l)] = dict(zip(mids, pos[1])); GF[(sd, l)] = dict(zip(mids, fire[1]))
                if l == 'ev1':
                    t = FT.ranks(F, p_)
                    chk = pd.Series(t).reindex(mids).fillna(0).astype(int).values
                    assert (chk == pos[0]).all(), (a, sd, 'θ = 0 の位置が ranks と違う (H4)')
        def mat(keys, i):
            return np.array([FT.rr([GP[(i, sd, l)].get(m, 0) for l, m in keys]) for sd in FA.SEEDS8])
        ek = [('ev1', m) for m in ke]
        PER0[a] = mat(ek, 0); PERg[a] = mat(ek, 1)
        p0 = np.array([[GP[(0, sd, 'ev1')].get(m, 0) for m in ke] for sd in FA.SEEDS8])
        fe = np.array([[bool(GF[(sd, 'ev1')].get(m, False)) for m in ke] for sd in FA.SEEDS8])
        pgm = np.array([[GP[(1, sd, 'ev1')].get(m, 0) for m in ke] for sd in FA.SEEDS8])
        lay = E.layer.values
        g0 = mat(gkeys, 0); g1 = mat(gkeys, 1)
        gl = G.lane.map(lambda l: 'mm2a' if l.startswith('mm2a') else 'mb32' if l == 'mb32' else 'e180').values
        gp0 = np.array([[GP[(0, sd, l)].get(m, 0) for l, m in gkeys] for sd in FA.SEEDS8])
        gfe = np.array([[bool(GF[(sd, l)].get(m, False)) for l, m in gkeys] for sd in FA.SEEDS8])
        res['arms'][a] = dict(
            grid=grid, theta_sel=TL[isel], theta_value=grid[isel], outcome=outcome, choose_D_H=dict(zip(TL, ch)), read_D_H=rd,
            h_oof_mrr=hoof, h_oof_n_q=int(X[bm].qid.nunique()),
            ev1_fire_rate={c: float(fe[:, lay == c].mean()) for c in LAY},
            ev1_overwrite={c: float(((p0 == 1) & fe)[:, lay == c].sum(1).mean()) for c in LAY},
            ev1_rescue={c: float(((p0 != 1) & fe & (pgm == 1))[:, lay == c].sum(1).mean()) for c in LAY},
            ev1_guard_minus_arm={c: float((PERg[a] - PER0[a]).mean(0)[lay == c].mean()) for c in LAY},
            guards3_fire_rate={k: float(gfe[:, gl == k].mean()) for k in ('mm2a', 'mb32', 'e180')},
            guards3_overwrite={k: float(((gp0 == 1) & gfe)[:, gl == k].sum(1).mean()) for k in ('mm2a', 'mb32', 'e180')},
            guards3_guard_minus_arm={k: float((g1 - g0).mean(0)[gl == k].mean()) for k in ('mm2a', 'mb32', 'e180')})
        log('守り', a, TL[isel], outcome, {c: round(v, 4) for c, v in res['arms'][a]['ev1_guard_minus_arm'].items()})
    # 腕+守り − A′+守り
    PP = {f'{a}+g': PERg[a] for a in PERg}
    res['pairs'] = {f'{a}+g-A_prime+g': pair(E, PP, f'{a}+g', 'A_prime+g') for a in PERg if a != 'A_prime'}
    PP.update({a: PER0[a] for a in PER0})
    res['pairs'].update({f'{a}+g-{a}': pair(E, PP, f'{a}+g', a) for a in ('X', 'A_prime') if a in PER0})
    json.dump(res, open(pg, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('guard.json を書いた')


# ---------------------------------------------------------------- review1 (考察レビュー 1 巡目の記録、判定は変えない)
R1_ARMS = ('A_prime', 'C', 'C_a', 'C_a_minus', 'C_b', 'C_b_minus', 'C_c1', 'C_minus', 'D', 'D_minus', 'D_T', 'D_T_minus_c1', 'X', 'D_r3', 'B', 'B_s',
           'K2_a', 'K2_b', 'K2_a_minus', 'K2_b_minus', 'B_ctx0')


def stage_review1():
    """judge.json (凍結の判定) は変えずに、考察レビュー 1 巡目の M1・M2・S1・S3・n2・n3 の数を p133-s2/review1.json に。
    M1 = K-set の割り直し (K2_*、sha256) の w と、それで読む練習問題の C1・r2 が判定の出口を変えないことの確かめ。
    M2 = {HOLDX の C1 を足すか} × {HOLDX の C2 を足すか} の 2×2 (A′・C_c1・C_a = H + C2・C) と交互作用、腕ごとの正例の library の水準。
    C_a・C_a⁻ は 21 腕の中から後で拾った腕なので採否に使わない (記録)"""
    pj = os.path.join(EV, 'review1.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    LY, E, G = load_inputs()
    PER = {}
    for a in R1_ARMS:
        pr = pickle.load(open(os.path.join(OUT, 'arms', a, 'pred.pkl'), 'rb'))
        assert pr['seeds'] == FA.SEEDS8, (a, pr['seeds'])
        PER[a] = per_ev1_from_pred(E, LY, pr['pred']['ev1'])
        assert (PER[a].mean(0) > 0).any(), (a, 'EV1 の RR が全 0 (配線)')
    J0 = json.load(open(os.path.join(EV, 'judge.json')))
    # identity: judge.json と同じ腕の対を同じ器で作り直すと同じ点 (読み直しの配線)
    for k, (a, b) in {'X-A_prime': ('X', 'A_prime'), 'D_minus-C_minus': ('D_minus', 'C_minus'), 'C_a_minus-C_b_minus': ('C_a_minus', 'C_b_minus')}.items():
        v = pair(E, PER, a, b)
        assert abs(v['D_EV1']['pt'] - J0['pairs'][k]['D_EV1']['pt']) < 1e-12, (k, '判定の数と違う')
    R = dict(prop='PROP-133', stage='考察レビュー 1 巡目の記録 (judge.json の判定は変えない)', arms=list(R1_ARMS))
    lay = E.layer.values
    c1 = lay == 'C1'
    npx = c1 & (E.source == 'np_examples').values
    # ---- M1 K-set の割り直し
    sync = json.load(open(os.path.join(EV, 'arms_sync.json')))
    k2m = pair(E, PER, 'K2_a_minus', 'K2_b_minus'); k2 = pair(E, PER, 'K2_a', 'K2_b')
    w2 = abs(k2m['C1']['pt']) / np.sqrt(2); w2s = abs(k2['C1']['pt']) / np.sqrt(2)
    dmc = J0['pairs']['D_minus-C_minus']; dc = J0['pairs']['D-C']
    npx_dmc = J0['npex']['D_minus-C_minus']['C1']['pt']
    c2r = (dmc['D_EV1']['hi_s'] < 0) and (dmc['C1']['pt'] < -2 * w2) and (npx_dmc < 0)
    R['kset2'] = dict(halves=sync['kset2']['kset2'], old_halves=sync['kset_old'], rule=sync['kset2']['kset2_rule'],
                      pairs={'K2_a_minus-K2_b_minus': k2m, 'K2_a-K2_b': k2,
                             'K2_a_minus-K2_b_minus|npex': pair(E, PER, 'K2_a_minus', 'K2_b_minus', mask=npx, cells=('C1',)).get('C1')},
                      w=float(w2), w_K2a_K2b=float(w2s), w_old_invalid=J0['kset']['w'],
                      D_minus_C_minus_C1=dmc['C1']['pt'], gt_2w=bool(dmc['C1']['pt'] > 2 * w2), D_C_C1=dc['C1']['pt'], D_C_gt_2w=bool(dc['C1']['pt'] > 2 * w2),
                      c1_practice_rule=c1_practice(dmc['C1']['pt'], npx_dmc, w2), c1_practice_rule_judge=J0['c1_practice_rule'],
                      r2_fire=bool(c2r), r2_fire_judge=J0['lb_arm']['steps'][0]['fire'])
    assert R['kset2']['c1_practice_rule']['choice'] == J0['c1_practice_rule']['choice'] and R['kset2']['r2_fire'] == R['kset2']['r2_fire_judge'], \
        ('新しい w で判定の出口が変わる', R['kset2'])
    # ---- M2 2×2 (C1 の足し × C2 の足し)
    tw = {k: pair(E, PER, *k.split('|')) for k in ('C_a|A_prime', 'C|C_a', 'C_c1|A_prime', 'C|C_c1', 'C_a_minus|A_prime', 'C|A_prime')}
    PI = dict(PER)
    PI['_I'] = PER['C'] - PER['C_a'] + PER['A_prime']      # I = (C − C_a) − (C_c1 − A′) = _I − C_c1
    tw['I = (C − C_a) − (C_c1 − A′)'] = pair(E, PI, '_I', 'C_c1')
    R['two_by_two'] = dict(pairs=tw, npex={k: pair(E, PER, *k.split('|'), mask=npx, cells=('C1',)).get('C1')
                                            for k in ('C_a|A_prime', 'C_c1|A_prime', 'C|C_a', 'C_a_minus|A_prime')},
                           note='C_a = H + HOLDX の C2 (HOLDX の C1 なし、旧 K-set の潰れで出来た腕)・C_a⁻ = H + C2⁻。後で拾った腕なので採否に使わない。'
                                'I の τ は C − C_a + A′ の seed ごとの値と C_c1 の SD から (近似)')
    # ---- M2 腕ごとの正例の library の水準と (ΔC1, ΔC2) の軸
    arms = pickle.load(open(os.path.join(OUT, 'arms.pkl'), 'rb'))
    TT = pd.read_parquet(os.path.join(OUT, 'train.parquet'), columns=['qid', 'kind', 'layer', 'y_mk', 'nref', 'lib'])
    tq = TT[TT.y_mk].sort_values(['qid', 'lib'], ascending=[True, False]).drop_duplicates('qid').set_index('qid')
    ax = {}
    for a in R1_ARMS:
        d = arms[a]
        qq = [x for x in d['qids'] if x in tq.index]
        t = tq.loc[qq]; w = np.array([d['wq'][x] for x in qq])
        m1 = (t.layer == 'C1').values
        row = dict(c1_lib=float(np.average(t.lib[m1], weights=w[m1])), c1_nref=float(np.average(t.nref[m1], weights=w[m1])),
                   c1_w_share_holdx=float(w[m1 & ~(t.kind == 'H').values].sum() / w[m1].sum()),
                   c1_lib_lt05=float(np.average((t.lib[m1] < 0.5).astype(float), weights=w[m1])),
                   w_share={ly: float(w[(t.layer == ly).values].sum() / w.sum()) for ly in LAY})
        if a != 'A_prime':
            row.update({f'd_{c}': float(PER[a].mean(0)[lay == c].mean() - PER['A_prime'].mean(0)[lay == c].mean()) for c in LAY})
            row['d_C2'] = 0.5 * (row['d_C2a'] + row['d_C2b'])
        ax[a] = row
    xs = [a for a in ax if a != 'A_prime']
    lv = np.array([ax[a]['c1_lib'] for a in xs]); d1 = np.array([ax[a]['d_C1'] for a in xs]); d2 = np.array([ax[a]['d_C2'] for a in xs])
    from scipy.stats import spearmanr
    xc2 = [a for a in xs if a not in ('B', 'B_s', 'B_ctx0', 'C_c1')]   # HOLDX の C2 を含む腕 (C2 の得の軸は C2 の問いがある腕で読む)
    R['axis'] = dict(arms=ax, spearman_c1lib_dC1=float(spearmanr(lv, d1)[0]), spearman_c1lib_dC2=float(spearmanr(lv, d2)[0]),
                     spearman_dC1_dC2=float(spearmanr(d1, d2)[0]), n_arms=len(xs),
                     with_c2={lv: dict(dC1=float(spearmanr([ax[a][lv] for a in xc2], [ax[a]['d_C1'] for a in xc2])[0]),
                                       dC2=float(spearmanr([ax[a][lv] for a in xc2], [ax[a]['d_C2'] for a in xc2])[0]))
                              for lv in ('c1_lib', 'c1_nref', 'c1_w_share_holdx')},
                     with_c2_arms=xc2, n_distinct_c1_level=len({round(ax[a]['c1_lib'], 6) for a in xs}),
                     note='腕は互いに独立でない (C1 の水準が同じ腕が多い)、後から見た記述。c1_lib = 腕の C1 の学習の問いの正解の行の lib の重みつき平均 (重み = 腕の wq)。d_* = 腕 − A′ の EV1 の層の点 (8 seed 平均)')
    # ---- S3 B − A′ を参照の本数の帯で、B_ctx0
    bands = ('ref<=10', 'ref11-100', 'ref>100')
    R['ref_bands'] = {}
    for a in ('B', 'B_s', 'B_ctx0', 'C_c1', 'C'):
        R['ref_bands'][f'{a}-A_prime'] = {b: pair(E, PER, a, 'A_prime', mask=c1 & (E.c1_ref == b).values, cells=('C1',)).get('C1') for b in bands}
    R['ref_bands']['n'] = {b: int((c1 & (E.c1_ref == b).values).sum()) for b in bands}
    R['B_ctx0'] = dict(pairs={k: pair(E, PER, *k.split('|')) for k in ('B_ctx0|A_prime', 'B_ctx0|B', 'B_ctx0|B_s')},
                       npex={k: pair(E, PER, *k.split('|'), mask=npx, cells=('C1',)).get('C1') for k in ('B_ctx0|A_prime', 'B|A_prime')},
                       meta=sync['kset2'], truth=dict(B=ax['B'], B_s=ax['B_s'], B_ctx0=ax['B_ctx0'], A_prime=ax['A_prime']))
    # ---- S1 ③ の土台ごとの符号
    R['r3_by_base'] = {k: dict(npex=pair(E, PER, *k.split('|'), mask=npx, cells=('C1',)).get('C1'), all=pair(E, PER, *k.split('|')))
                       for k in ('D_r3|D', 'X|D_T')}
    # ---- n2 源の表の CI (judge.json の by_source から抜く)
    R['by_source_ci'] = {k: {p: dict(pt=v['pt'], lo_s=v['lo_s'], hi_s=v['hi_s'], n=v['n']) for p, v in d_.items()} for k, d_ in J0['by_source'].items()}
    R['by_source_ci_C_minus_A_prime'] = {f'{ly}|{s}': pair(E, PER, 'C', 'A_prime', mask=(lay == ly) & (E.source == s).values, cells=(ly,)).get(ly)
                                        for ly in ('C2a', 'C2b') for s in sorted(set(E.source[lay == ly]))}
    # ---- n3 守りつきの土台の規則
    Gd = json.load(open(os.path.join(EV, 'guard.json')))
    R['base_rule_guarded'] = dict(arm='D_r3+守り', **base_rule(Gd['pairs']['D_r3+g-A_prime+g']))
    json.dump(R, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('review1', 'w2', round(w2, 4), 'w2s', round(w2s, 4), 'halves', R['kset2']['halves'],
        '2x2', {k: {c: round(v[c]['pt'], 4) for c in ('D_EV1',) + LAY} for k, v in tw.items()},
        'B_ctx0', {c: round(R['B_ctx0']['pairs']['B_ctx0|A_prime'][c]['pt'], 4) for c in ('D_EV1',) + LAY},
        'axis rho', R['axis']['spearman_c1lib_dC1'], R['axis']['spearman_c1lib_dC2'])


# ---------------------------------------------------------------- review2 (考察レビュー 2 巡目の記録、判定は変えない)
def stage_review2():
    """judge.json・guard.json・review1.json は変えずに、考察レビュー 2 巡目の R2-M1・R2-M3・R2-S1・R2-S2 の数を p133-s2/review2.json に。
    R2-M3 = 守りつきの D_r3+g − A′+g を np-examples 241 と未使用の天然物で (θ は guard.json の値をそのまま使い、選び直さない。
            guard.json の点と 1e-12 で一致することで配線を確かめる)。
    R2-M1 = 層ごとの床 (K2 の 2 回の実現 = 無作為の半分どうしの差の RMS、2 腕の対の床。4 腕の対比 (I) は √2 倍) と、
            同じ床で読む差の一覧 (|点| / 床)。
    R2-S1・S2 = 軸の Spearman を 20 腕・16 腕・二重数え (C_b ≡ C・C_b⁻ ≡ C⁻) を除いた 14 腕で、C1 の水準の数"""
    import guard as GD   # scripts/p134/guard.py
    pj = os.path.join(EV, 'review2.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    LY, E, G = load_inputs()
    lay = E.layer.values
    c1 = lay == 'C1'
    npx = c1 & (E.source == 'np_examples').values
    unu = c1 & (E.source != 'np_examples').values
    Gd = json.load(open(os.path.join(EV, 'guard.json')))
    R1 = json.load(open(os.path.join(EV, 'review1.json')))
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    F = GD.attach_e1(F, 'ev1'); F['y'] = LY['ev1']
    ke = list(E.molecule_id)
    PER = {}
    for a in ('A_prime', 'D_r3', 'D', 'X', 'C_a', 'C_a_minus', 'C', 'C_c1', 'K2_a', 'K2_b', 'K2_a_minus', 'K2_b_minus', 'B', 'B_ctx0',
              'D_T', 'D_T_minus_c1', 'C_minus', 'D_minus'):
        pr = pickle.load(open(os.path.join(OUT, 'arms', a, 'pred.pkl'), 'rb'))
        assert pr['seeds'] == FA.SEEDS8, (a, pr['seeds'])
        PER[a] = per_ev1_from_pred(E, LY, pr['pred']['ev1'])
        if a in ('A_prime', 'D_r3'):
            th = float(Gd['arms'][a]['theta_value'])
            pg = []
            for sd in FA.SEEDS8:
                p_, r_ = pr['pred']['ev1'][sd]
                mids, pos, _ = GD.guard_pos_ids(F.molecule_id.values, F, p_, r_, [0.0, th])
                d1 = dict(zip(mids, pos[1]))
                pg.append(FT.rr([d1.get(m, 0) for m in ke]))
            PER[f'{a}+g'] = np.array(pg)
    # 配線: guard.json の D_r3+g − A′+g と同じ点
    gp = pair(E, PER, 'D_r3+g', 'A_prime+g')
    ref = Gd['pairs']['D_r3+g-A_prime+g']
    for c in ('D_EV1',) + LAY:
        assert abs(gp[c]['pt'] - ref[c]['pt']) < 1e-12, (c, gp[c]['pt'], ref[c]['pt'], '守りつきの採点し直しが guard.json と違う')
    R = dict(prop='PROP-133', stage='考察レビュー 2 巡目の記録 (judge・guard・review1 の判定は変えない)',
             theta=dict(A_prime=Gd['arms']['A_prime']['theta_value'], D_r3=Gd['arms']['D_r3']['theta_value']))

    def c1m(P_, a, b, mk):
        return pair(E, P_, a, b, mask=mk, cells=('C1',)).get('C1')
    # ---- R2-M3 守りつきの LB の腕 − 今の土台 (守りつき)、np-examples と未使用の天然物
    R['m3'] = dict(
        all={'D_r3+g-A_prime+g': gp, 'D_r3-A_prime': pair(E, PER, 'D_r3', 'A_prime')},
        npex={'D_r3+g-A_prime+g': c1m(PER, 'D_r3+g', 'A_prime+g', npx), 'D_r3-A_prime': c1m(PER, 'D_r3', 'A_prime', npx),
              'D_r3+g-D_r3': c1m(PER, 'D_r3+g', 'D_r3', npx), 'A_prime+g-A_prime': c1m(PER, 'A_prime+g', 'A_prime', npx)},
        unused={'D_r3+g-A_prime+g': c1m(PER, 'D_r3+g', 'A_prime+g', unu), 'D_r3-A_prime': c1m(PER, 'D_r3', 'A_prime', unu)},
        lvl_npex={a: float(PER[a][:, npx].mean()) for a in ('A_prime', 'A_prime+g', 'D_r3', 'D_r3+g')},
        n=dict(npex=int(npx.sum()), unused=int(unu.sum())),
        note='θ は guard.json の腕ごとの q50 をそのまま (選び直さない)。守りは EV1 の ev1 lane だけで掛け直した')
    # ---- R2-M1 層ごとの床
    k2 = {'K2_a-K2_b': pair(E, PER, 'K2_a', 'K2_b'), 'K2_a_minus-K2_b_minus': pair(E, PER, 'K2_a_minus', 'K2_b_minus')}
    k2n = {'K2_a-K2_b': c1m(PER, 'K2_a', 'K2_b', npx), 'K2_a_minus-K2_b_minus': c1m(PER, 'K2_a_minus', 'K2_b_minus', npx)}
    floor = {c: float(np.sqrt(np.mean([k2[k][c]['pt'] ** 2 for k in k2]))) for c in ('D_EV1',) + LAY}
    floor['C1_npex'] = float(np.sqrt(np.mean([k2n[k]['pt'] ** 2 for k in k2n])))
    R['floor'] = dict(per_layer=floor, k2_points={k: {c: v[c]['pt'] for c in ('D_EV1',) + LAY} for k, v in k2.items()},
                      k2_npex={k: v['pt'] for k, v in k2n.items()},
                      rule='床 = K2 の 2 回の実現 (無作為な半分どうしの差) の点の RMS。2 腕の対はこの床、4 腕の対比 (交互作用 I) は √2 倍。'
                           '2 回の実現なので σ の 95% 区間は推定の ~0.5〜6 倍 (粗い)')
    PI = dict(PER); PI['_I'] = PER['C'] - PER['C_a'] + PER['A_prime']
    con = {'I = (C − C_a) − (C_c1 − A′)': ('_I', 'C_c1', np.sqrt(2)), 'B_ctx0 − A′': ('B_ctx0', 'A_prime', 1), 'B_ctx0 − B': ('B_ctx0', 'B', 1),
           'D − C': ('D', 'C', 1), 'D⁻ − C⁻': ('D_minus', 'C_minus', 1), 'D_T−c1 − D': ('D_T_minus_c1', 'D', 1), 'D_T − D': ('D_T', 'D', 1),
           'C_a − A′': ('C_a', 'A_prime', 1), 'C_a⁻ − A′': ('C_a_minus', 'A_prime', 1), 'C_c1 − A′': ('C_c1', 'A_prime', 1),
           'C − C_c1': ('C', 'C_c1', 1), 'D_r3 − D': ('D_r3', 'D', 1), 'X − D_T': ('X', 'D_T', 1), 'X − A′': ('X', 'A_prime', 1),
           'D_r3 − A′': ('D_r3', 'A_prime', 1), 'D_r3+g − A′+g': ('D_r3+g', 'A_prime+g', 1)}
    tab = {}
    for k, (a, b, m) in con.items():
        v = pair(E, PI, a, b); vn = c1m(PI, a, b, npx)
        row = {c: dict(pt=v[c]['pt'], lo_s=v[c]['lo_s'], hi_s=v[c]['hi_s'], floor=float(m * floor[c]), x_floor=float(abs(v[c]['pt']) / (m * floor[c])))
               for c in ('D_EV1',) + LAY}
        row['C1_npex'] = dict(pt=vn['pt'], lo_s=vn['lo_s'], hi_s=vn['hi_s'], floor=float(m * floor['C1_npex']),
                              x_floor=float(abs(vn['pt']) / (m * floor['C1_npex'])))
        tab[k] = row
    R['floor_table'] = tab
    # ---- R2-S1・S2 軸の Spearman (review1.json の axis.arms から)
    from scipy.stats import spearmanr
    ax = R1['axis']['arms']
    xs20 = [a for a in ax if a != 'A_prime']
    xc2 = R1['axis']['with_c2_arms']
    x14 = [a for a in xc2 if a not in ('C_b', 'C_b_minus')]

    def rho(arms, lv, d):
        return float(spearmanr([ax[a][lv] for a in arms], [ax[a][d] for a in arms])[0])
    R['axis2'] = {name: dict(n=len(arms), n_level=len({round(ax[a]['c1_lib'], 6) for a in arms}),
                             **{f'{lv}|{d}': rho(arms, lv, d) for lv in ('c1_lib', 'c1_nref', 'c1_w_share_holdx') for d in ('d_C1', 'd_C2')})
                  for name, arms in (('all20', xs20), ('with_c2_16', xc2), ('with_c2_no_dup_14', x14))}
    R['axis2']['dup_check'] = {f'{a}={b}': all(abs(ax[a][f'd_{c}'] - ax[b][f'd_{c}']) < 1e-12 for c in LAY) for a, b in (('C', 'C_b'), ('C_minus', 'C_b_minus'))}
    json.dump(R, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    m = R['m3']['npex']['D_r3+g-A_prime+g']
    log('review2', 'npex D_r3+g − A′+g', f"{m['pt']:+.4f} [{m['lo_s']:+.4f}, {m['hi_s']:+.4f}]", 'floor', {k: round(v, 4) for k, v in floor.items()},
        'axis2', R['axis2'])


# ---------------------------------------------------------------- selftest (作り物の腕)
def stage_selftest():
    """A (δ@up1) の予測から作り物の腕を作り、identity と判定の分岐を確かめる。fit_arms の腕の予測は読まない"""
    feats, _ = FA.feats_mono()
    LY, E, G = load_inputs()
    pa = a_pred(feats)
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=['molecule_id', 'mkey'])
    mid = F.molecule_id.astype(str).values
    y = LY['ev1']
    lay_of = dict(zip(E.molecule_id, E.layer))
    rng = np.random.default_rng(0)
    pick = {m: rng.random() < 0.3 for m in E.molecule_id}

    def shift(sign, layers=LAY, mag=0.5):
        out = {}
        for sd, (p_, r_) in pa['ev1'].items():
            m = np.array([(yy and pick.get(mm, False) and lay_of.get(mm) in layers) for mm, yy in zip(mid, y)])
            out[sd] = (np.clip(p_ + sign * mag * m, 0, 1), r_)
        return out
    base = per_ev1_from_pred(E, LY, pa['ev1'])
    up = per_ev1_from_pred(E, LY, shift(+1))
    dn = per_ev1_from_pred(E, LY, shift(-1))
    c1dn = per_ev1_from_pred(E, LY, shift(-1, layers=('C1',)))
    rep = {}
    # 1) identity: 同じ予測の 2 腕 → 差 0、tie
    PER = {a: base.copy() for a in ROLE if a not in ('Ar71', 'Ar50')}
    R0 = judge_core(E, PER)
    rep['identity'] = dict(pt=R0['main']['D_EV1']['pt'], verdict=R0['verdict'], ladder_sum=R0['ladder']['sum'], w=R0['kset']['w'],
                           lb=R0['lb_arm']['arm'], base_switch=R0['base_rule']['switch'], c1=R0['c1_practice_rule'])
    assert R0['main']['D_EV1']['pt'] == 0 and R0['verdict'] == 'tie' and R0['base_rule']['switch'] is False and R0['lb_arm']['arm'] == 'X'
    assert R0['c1_practice_rule']['choice'] == '問いだけ'
    # 2) X を上げる → positive、土台を替える。seed の揺れを作るため seed ごとに少し違う腕を混ぜる
    PER2 = dict(PER); PER2['X'] = up.copy()
    for k in range(len(PER2['X'])):
        PER2['X'][k] = up[k] if k % 2 == 0 else (0.5 * up[k] + 0.5 * base[k])
    R1 = judge_core(E, PER2)
    rep['up'] = dict(pt=R1['main']['D_EV1']['pt'], lo_s=R1['main']['D_EV1']['lo_s'], verdict=R1['verdict'], base=R1['base_rule'])
    assert R1['verdict'] == 'positive' and R1['base_rule']['switch'] is True
    # 3) X を下げる → rejected
    PER3 = dict(PER); PER3['X'] = dn
    R2 = judge_core(E, PER3)
    rep['down'] = dict(pt=R2['main']['D_EV1']['pt'], verdict=R2['verdict'])
    assert R2['verdict'] == 'rejected'
    # 4) X の C2 を上げ C1 を下げる → D_EV1 の点は > 0 でも層の条件で土台は替えない
    mix = up.copy()
    c1 = (E.layer == 'C1').values
    mix[:, c1] = c1dn[:, c1]
    PER4 = dict(PER); PER4['X'] = mix
    R3 = judge_core(E, PER4)
    rep['c1_down'] = dict(pt=R3['main']['D_EV1']['pt'], C1=R3['main']['layers']['C1']['pt'], base=R3['base_rule'])
    assert R3['base_rule']['switch'] is False
    # 4b) X・D_T・D とも C1 を下げる (r3・r4 は発火しない) → LB の腕は X のまま、層の条件で土台は替えない
    PER4b = dict(PER); PER4b['X'] = mix; PER4b['D_T'] = mix; PER4b['D'] = mix
    R3b = judge_core(E, PER4b)
    rep['c1_down_xonly'] = dict(lb=R3b['lb_arm']['arm'], base=R3b['base_rule'])
    assert R3b['lb_arm']['arm'] == 'X' and R3b['base_rule']['pt_pos'] and not R3b['base_rule']['layer_pt_gt_eps'] and R3b['base_rule']['switch'] is False
    # 5) D⁻ を C1 で下げる → 練習問題の C1 の規則の分岐 (np-examples の側も下がる → 構造ごと)
    PER5 = dict(PER); PER5['D_minus'] = c1dn
    R4 = judge_core(E, PER5)
    rep['making_down'] = dict(dmc=R4['making'], c1=R4['c1_practice_rule'])
    assert R4['c1_practice_rule']['choice'] == '構造ごと'
    # 6) D_T を np-examples で下げる → r3 で enveda-180 を抜く (D + ③ は未作成として出る)
    PER6 = dict(PER); PER6['D_T'] = c1dn; PER6['X'] = c1dn
    R5 = judge_core(E, PER6)
    rep['r3'] = R5['lb_arm']
    assert R5['lb_arm']['steps'][1]['fire']
    rep['c1_table_cells'] = len(R0['c1_table']); rep['c1_axes'] = E.attrs.get('c1_axes')
    p = os.path.join(EV, os.environ.get('P133J_SELFTEST', 'judge_selftest.json'))
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない。別の名前は P133J_SELFTEST で)'
    json.dump(rep, open(p, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('selftest 通過', json.dumps(rep, ensure_ascii=False, default=FA._j)[:1500])


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['judge', 'guard', 'selftest', 'review1', 'review2'])
    a = ap.parse_args()
    dict(judge=stage_judge, guard=stage_guard, selftest=stage_selftest, review1=stage_review1, review2=stage_review2)[a.stage]()
