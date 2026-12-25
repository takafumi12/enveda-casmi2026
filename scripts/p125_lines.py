"""PROP-125 分布型の線 (rules.json health_cell.distribution + rules_add6 B2 + rules_add7 C1・r1・r2): smoke の 6 lane の p125_health.json から
線 = max(6 lane の最大値, 6 lane の合算の割合 p の n = 400 の二項の 99.9% 上端 p + 3.29·√(p(1−p)/400), 床) を 1e-6 単位で切り上げ。
  床 (rules_add6 B2) = max(起点, k*/n_h)。起点は flat_frac 3/400・cov_miss 0.005。p_u = 合算 x/N の片側 95% Clopper–Pearson 上端
  (x = 0 なら ≈ 3/N)、n_h = hidden 400 分子での単位の数 (6 lane の 1 分子あたりの最小・最大で 2 通り)、k* = P(Bin(n_h, p_u) > k) ≤ 0.05 の最小の k。
  → 「真の率が 6 lane と両立する上側でも hidden で誤って止まる確率 ≤ 5%」。単位は flat_frac = 分子 (multi_mols)、cov_miss = 行 (C を使う分子の適用行)
  cov_miss_gl / cov_miss_ice = 1 − (適用分子の行で点のある行) / (適用分子の行) (rules_add6 B1: α_d に戻した分子の行は除く)、flat_frac = max(腕の flat_mols) / multi_mols
  [rules_add7 C1] 行の単位の線 (cov_miss) には分子の単位の場面も床に入れる: runner が status ok のまま 1 分子に点を 1 つも付けないと
  その分子の ~100 行がまとめて欠ける (α_d に戻らず cov に残る)。床_mol = k*_mol × (1 分子あたりの最大行数) / (hidden の適用行の最小)、
  k*_mol = P(Bin(n_h_mol, p_u_mol) > k) ≤ 0.05 の最小の k、p_u_mol = 合算 x_mol / N_mol の片側 95% CP 上端
  (x_mol = 適用分子のうち適用行の半分超が欠けた分子、N_mol = 6 lane の適用分子 (C の表の分子 ∩ 適用分子) の合算)、
  n_h_mol = 400 × (適用分子 / C の表の分子) の 6 lane の最小・最大 (k* の大きい方)、最大行数 = 6 lane の C の表の 1 分子あたりの行数の最大、
  hidden の適用行の最小 = 400 × (適用行 / C の表の分子) の 6 lane の最小。床 = max(起点, 行の床, 分子の床)
  他の分布型の線 (NB に固定値で入っているもの: fallback 0.2) も同じ規則で点検し checks に記録する (線は変えない)。固定値が床より低ければ「要司令」
  [rules_add8] pc_window_miss (PC の smiles が窓に無い行の割合) は NB の固定値 0.001 をやめ、lines.json の 4 つ目の線にする (司令 11-03):
  線 = max(6 lane の最大値, 合算の 99.9% 上端, 床) を 1e-6 で切り上げ、床 = max(起点 0.001 (旧の固定値), 行の床 k*/n_h, 分子の床)。
  分子の床 = k*_mol × 25 (1 分子の PC の最大行数、NB の list[:25]) / (hidden の PC の行の最小 = 400 × (pc の行 / C の表の分子) の 6 lane の最小)、
  x_mol は 6 lane の欠けた行の数で上から抑え (分子ごとの値は health に無い)、N_mol = 6 lane の C の表の分子、n_h_mol = 400
  [rules_add7 r1] 線は 1e-6 単位の切り上げ (丸めで k*/n_h を下回らない)
  [rules_add7 r2] どの lane でも fallback.n > 0 なら lines.json を作らず「要司令」で exit 3 (その場で規則を決めない)
  [rules_add6 R16] 各 lane の run.json の nb_sha256 == smoke の NB (2a1f4486) を assert してから線を出す
  [rules_add9] B1 = selftest は 6 lane の実際の mols・app (PROJ121) を main と同じ lines_from に通す / B2 = cov 2 つと pc の線は ≤ 0.10 焼く・
  ≤ 0.25 焼いて報告・> 0.25 は lines.json を書かず exit 3 / R1 = 分子の床は (k*_mol + 0.5) × 最大行数 / 最小 / R2 = 余裕を採る (n_h_mol は最大、
  分母は最小の lane) / R3 = 各 lane に p125_usable.check を assert / R6 = x_mol_any の床を記録だけ
出力: experiments/evidence/p125-smoke/lines.json ({"lines": {...}, "per_lane": ..., "pooled": ..., "floor": ..., "checks": ...})。既にあれば上書きしない
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_lines.py [--force]
       scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_lines.py --selftest   (床の式の単体の検査、書き込みなし)
"""
import argparse, json, math, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SM = os.path.join(os.path.realpath(os.path.join(ROOT, 'data/processed')), 'p125/smoke')
EV = os.path.join(ROOT, 'experiments/evidence/p125-smoke')
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
N = 400
SMOKE_NB_SHA = '2a1f44868435e61f773f127d43c55ef5f682d7e4b44f2d29e73e3817e2c37160'   # p125-smoke 2・3 巡目の NB (b)
START = dict(flat_frac=3 / 400, cov_miss_gl=0.005, cov_miss_ice=0.005, pc_window_miss=0.001)   # rules_add6 B2 の起点 (司令 11-03)、pc は rules_add8 (旧の固定値)
ALPHA = 0.05
PC_MAXROWS = 25   # NB の pc の行は分子あたり list[:25]
MOL_HALF = 0.5   # [rules_add9 R1] 分子の床は (k*_mol + 0.5) × 最大行数 / 最小
CAP_KEYS = ('cov_miss_gl', 'cov_miss_ice', 'pc_window_miss')   # [rules_add9 B2] 上限を当てる線
CAP_OK, CAP_STOP = 0.10, 0.25   # [rules_add9 B2] ≤ 0.10 焼く / ≤ 0.25 焼いて報告 / > 0.25 は lines.json を書かず exit 3
# [rules_add9 B1] selftest の入力 = 6 lane の実際の mols・app (p121 smoke の同じ lane の A.parquet の A_a_inB・gl_out/ice_out・pc_lists_v5 から。
# p125 smoke の e180_400・mb32_off の ctab.parquet・health と全項目一致を確認、experiments/evidence/p125-rule/add9_proj.json)。
# gl・ice = (適用分子, 適用行)。p125 smoke 3 巡目の 4 lane (mb32・jnp_c1・rest_0〜2) の出力は見ていない
PROJ121 = {'mb32': dict(mols=32, multi_mols=32, max_rows_per_mol=100, gl=(16, 1231), ice=(16, 1231), pc_rows=800),
           'jnp_c1': dict(mols=250, multi_mols=250, max_rows_per_mol=107, gl=(210, 19343), ice=(216, 19930), pc_rows=6150),
           'e180_400': dict(mols=400, multi_mols=400, max_rows_per_mol=110, gl=(96, 9283), ice=(107, 10346), pc_rows=10000),
           'rest_0': dict(mols=391, multi_mols=391, max_rows_per_mol=110, gl=(95, 9143), ice=(101, 9727), pc_rows=9775),
           'rest_1': dict(mols=391, multi_mols=391, max_rows_per_mol=110, gl=(110, 10366), ice=(123, 11613), pc_rows=9775),
           'rest_2': dict(mols=390, multi_mols=390, max_rows_per_mol=110, gl=(107, 10398), ice=(118, 11460), pc_rows=9750)}


def upper(p):
    return p + 3.29 * math.sqrt(max(p * (1 - p), 0.0) / N)


def binom_cdf(k, n, p):
    """P(X ≤ k), X ~ Bin(n, p)。log 空間で pmf を足す"""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    k = min(int(k), n)
    if k < 0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    s = 0.0
    for i in range(k + 1):
        s += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(s, 1.0)


def cp_upper(x, n, alpha=ALPHA):
    """片側 (1−alpha) の Clopper–Pearson 上端: P(Bin(n, p) ≤ x) = alpha を解く"""
    if x >= n:
        return 1.0
    lo, hi = x / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(x, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def kstar(n_h, p_u, alpha=ALPHA):
    """P(Bin(n_h, p_u) > k) ≤ alpha の最小の k"""
    k = 0
    while 1 - binom_cdf(k, n_h, p_u) > alpha:
        k += 1
    return k


def floor_rule(x, n_pool, n_h_list, start):
    p_u = cp_upper(x, n_pool)
    sc = []
    for nh in n_h_list:
        nh = max(int(round(nh)), 1)
        k = kstar(nh, p_u)
        sc.append(dict(n_h=nh, k_star=k, floor=k / nh, p_false_stop_at_floor=1 - binom_cdf(k, nh, p_u)))
    f = max(s['floor'] for s in sc)
    return dict(x=x, n_pooled=n_pool, p_u=p_u, scenarios=sc, rule_floor=f, start=start, floor=max(start, f) if start is not None else f)


def floor_mol(x_mol, n_mol_pool, n_h_mol_list, max_rows, min_rows_h):
    """[rules_add7 C1・rules_add9 R1] 分子の単位の場面: k*_mol 分子の行がまとめて欠けても (各分子が最大行数) 線を越えない床。
    [rules_add9 R1] 床 = (k*_mol + 0.5) × 最大行数 / 最小 (k*_mol 分子ちょうどで hidden の分母が最小を少し割っても止まらない余裕)"""
    p_u = cp_upper(x_mol, n_mol_pool)
    sc = []
    for nh in n_h_mol_list:
        nh = max(int(round(nh)), 1)
        k = kstar(nh, p_u)
        sc.append(dict(n_h_mol=nh, k_star_mol=k, floor=(k + MOL_HALF) * max_rows / min_rows_h, p_false_stop=1 - binom_cdf(k, nh, p_u)))
    return dict(x_mol=x_mol, n_mol_pooled=n_mol_pool, p_u_mol=p_u, max_rows_per_mol=max_rows, min_app_rows_hidden=min_rows_h,
                scenarios=sc, floor=max(x['floor'] for x in sc))


def ceil6(v):
    """[rules_add7 r1] 1e-6 単位の切り上げ (float の誤差で v を下回れば 1e-6 足す)"""
    c = math.ceil(v * 1e6) / 1e6
    return c if c >= v else c + 1e-6


def _fin(v):
    return v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def mol_stats(w):
    """lane の C の表 (p125/ctab.parquet) と本体の gl_out・ice_out から、適用分子ごとの行数と欠けの割合 (c125.nbio.app_mols と同じ定義)"""
    import pandas as pd
    F = pd.read_parquet(os.path.join(w, 'p125/ctab.parquet'), columns=['molecule_id', 'gl', 'ice'])
    mid = F.molecule_id.astype(str)
    out = dict(max_rows_per_mol=int(mid.value_counts().max()), c_mols=int(mid.nunique()))
    for k, f in (('gl', 'gl_work/gl_out.json'), ('ice', 'ice_work/ice_out.json')):
        D = json.load(open(os.path.join(w, f)))
        app = {str(m) for m, d in D.items() if any(_fin(v) for v in (d or {}).values())}
        g = F[mid.isin(app)]
        st = g[k].isna().groupby(g.molecule_id.astype(str)).agg(['size', 'mean'])
        assert len(st) > 0, (w, k, '適用分子が C の表に 0 (配線切れ)')
        out[k] = dict(app_mols=int(len(st)), app_rows=int(st['size'].sum()), x_mol=int((st['mean'] > 0.5).sum()),
                      x_mol_any=int((st['mean'] > 0).sum()), max_rows=int(st['size'].max()))
    return out


def lines_from(L):
    """[rules_add9 B1] 6 lane の集計 L から線・床・上限の判定を出す (main と selftest が同じ関数を使う)。
    L = {lane: dict(mols, multi_mols, flat_mols, max_rows_per_mol, pc_rows, pc_miss, fb_n, fb_elig,
                    gl=dict(app_mols, app_rows, miss_rows, x_mol, x_mol_any), ice=dict(...), vals=dict(4 key の lane の値))}"""
    tot = dict(gl_app=0, gl_miss=0, ice_app=0, ice_miss=0, flat=0, multi=0, pc_miss=0, pc_tot=0, fb_n=0, fb_elig=0, mols=0)
    ratio = dict(multi=[], gl=[], ice=[], pc=[], elig=[])
    mol = dict(gl=dict(app_mols=0, x_mol=0, x_mol_any=0), ice=dict(app_mols=0, x_mol=0, x_mol_any=0))
    ratio_mol = dict(gl=[], ice=[])
    maxrows = 0
    for ln, v in L.items():
        for k in ('gl', 'ice'):
            tot[f'{k}_app'] += v[k]['app_rows']; tot[f'{k}_miss'] += v[k]['miss_rows']
            for q in ('app_mols', 'x_mol', 'x_mol_any'):
                mol[k][q] += v[k][q]
            ratio_mol[k].append(v[k]['app_mols'] / v['mols'])
            ratio[k].append(v[k]['app_rows'] / v['mols'])
        maxrows = max(maxrows, v['max_rows_per_mol'])
        tot['flat'] += v['flat_mols']; tot['multi'] += v['multi_mols']
        tot['pc_miss'] += v['pc_miss']; tot['pc_tot'] += v['pc_rows']
        tot['fb_n'] += v['fb_n']; tot['fb_elig'] += v['fb_elig']; tot['mols'] += v['mols']
        ratio['multi'].append(v['multi_mols'] / v['mols']); ratio['pc'].append(v['pc_rows'] / v['mols'])
        ratio['elig'].append(v['fb_elig'] / v['mols'])
    nh = lambda k: [N * min(ratio[k]), N * max(ratio[k])]
    pooled = dict(cov_miss_gl=tot['gl_miss'] / tot['gl_app'], cov_miss_ice=tot['ice_miss'] / tot['ice_app'], flat_frac=tot['flat'] / tot['multi'],
                  pc_window_miss=tot['pc_miss'] / tot['pc_tot'])
    floor = dict(cov_miss_gl=floor_rule(tot['gl_miss'], tot['gl_app'], nh('gl'), START['cov_miss_gl']),
                 cov_miss_ice=floor_rule(tot['ice_miss'], tot['ice_app'], nh('ice'), START['cov_miss_ice']),
                 flat_frac=floor_rule(tot['flat'], tot['multi'], nh('multi'), START['flat_frac']),
                 pc_window_miss=floor_rule(tot['pc_miss'], tot['pc_tot'], nh('pc'), START['pc_window_miss']))
    for k in ('gl', 'ice'):   # [rules_add7 C1] 分子の単位の場面。n_h_mol は 6 lane の最小・最大、分母は最小 (R2: 余裕を採る組み合わせ)
        nhm = [N * min(ratio_mol[k]), N * max(ratio_mol[k])]
        fm = floor_mol(mol[k]['x_mol'], mol[k]['app_mols'], nhm, maxrows, N * min(ratio[k]))
        f = floor[f'cov_miss_{k}']
        f['floor_rows'] = f['floor']
        f['mol'] = fm
        f['floor'] = max(f['floor'], fm['floor'])
        # [rules_add9 R6] x_mol_any (適用行が 1 行でも欠けた分子) で計算した床を並べて記録する (判定には使わない)
        fa = floor_mol(mol[k]['x_mol_any'], mol[k]['app_mols'], nhm, maxrows, N * min(ratio[k]))
        f['mol_any_record_only'] = dict(x_mol_any=mol[k]['x_mol_any'], floor_mol=fa['floor'], floor=max(f['floor_rows'], fa['floor']),
                                        line_if_used=ceil6(max(max(v['vals'][f'cov_miss_{k}'] for v in L.values()), upper(pooled[f'cov_miss_{k}']),
                                                              f['floor_rows'], fa['floor'])))
    # [rules_add8] pc も分子の中で群れる: x_mol は欠けた行の数で上から抑え、1 分子の最大行数 25、N_mol = C の表の分子、n_h_mol = 400
    fp = floor['pc_window_miss']
    fp['floor_rows'] = fp['floor']
    fp['mol'] = floor_mol(tot['pc_miss'], tot['mols'], [N], PC_MAXROWS, N * min(ratio['pc']))
    fp['floor'] = max(fp['floor'], fp['mol']['floor'])
    lines = {k: ceil6(max(max(v['vals'][k] for v in L.values()), upper(pooled[k]), floor[k]['floor'])) for k in pooled}   # [rules_add7 r1]
    assert all(v is not None and v > 0 for v in lines.values()), lines
    ffb = floor_rule(tot['fb_n'], tot['fb_elig'], nh('elig'), None)
    checks = dict(fallback_frac=dict(line=0.2, rule_floor=ffb['rule_floor'], ok=0.2 >= ffb['rule_floor'], detail=ffb))
    return dict(lines=lines, pooled=pooled, totals=tot, mol_totals=mol, ratio_mol=ratio_mol, max_rows_per_mol=maxrows,
                floor=floor, checks=checks, ratio_per_mol=ratio, cap=cap_check(lines))


def cap_check(lines):
    """[rules_add9 B2] cov 2 つと pc の線の上限: ≤ 0.10 は焼く / 0.10 < 線 ≤ 0.25 は焼くが記録して返答で報告 / > 0.25 は lines.json を書かず exit 3
    (≥ 0.5 の配線切れを 2 倍の余裕で捕まえる)。flat_frac は対象外 (記録だけ)"""
    out = {}
    for k in CAP_KEYS:
        v = lines[k]
        out[k] = dict(line=v, status='bake' if v <= CAP_OK else ('bake_report' if v <= CAP_STOP else 'stop'))
    out['flat_frac'] = dict(line=lines['flat_frac'], status='record_only')
    return out


def selftest():
    # 0 件・N 2000 → p_u ≈ 3/2000 (rule of three)、n_h 400 で平均 0.6 → k* = 2 (P(X>2) ≈ 0.023、P(X>1) ≈ 0.12)
    pu = cp_upper(0, 2000)
    assert abs(pu - 0.0014967) < 2e-5, pu
    assert kstar(400, pu) == 2, kstar(400, pu)
    r = floor_rule(0, 2000, [400, 380], 3 / 400)
    assert r['floor'] == 3 / 400 and r['rule_floor'] <= 3 / 380 + 1e-12, r
    assert 1 - binom_cdf(3, 400, pu) <= 0.05
    assert upper(0.0) == 0.0
    r5 = floor_rule(5, 2000, [400, 380], None)
    assert r5['p_u'] > 5 / 2000 and r5['rule_floor'] >= r['rule_floor'], r5
    assert all(sc['p_false_stop_at_floor'] <= 0.05 for sc in r5['scenarios']), r5
    # [rules_add9 B1] 入力は 6 lane の実際の mols・app (PROJ121 = p121 smoke の同じ lane、e180_400・mb32_off は p125 smoke の ctab と一致を確認済み)。
    # 欠けは 0 の見込み (x = 0)。main と同じ lines_from を通す
    L = {ln: dict(mols=v['mols'], multi_mols=v['multi_mols'], flat_mols=0, max_rows_per_mol=v['max_rows_per_mol'], pc_rows=v['pc_rows'], pc_miss=0,
                  fb_n=0, fb_elig=v['mols'],
                  gl=dict(app_mols=v['gl'][0], app_rows=v['gl'][1], miss_rows=0, x_mol=0, x_mol_any=0),
                  ice=dict(app_mols=v['ice'][0], app_rows=v['ice'][1], miss_rows=0, x_mol=0, x_mol_any=0),
                  vals=dict(cov_miss_gl=0.0, cov_miss_ice=0.0, flat_frac=0.0, pc_window_miss=0.0)) for ln, v in PROJ121.items()}
    R = lines_from(L)
    sg, si, sp = R['floor']['cov_miss_gl']['mol'], R['floor']['cov_miss_ice']['mol'], R['floor']['pc_window_miss']['mol']
    # jnp_c1 は 250 分子: n_h_mol = 400×210/250 = 336 (GL)・400×216/250 ≈ 346 (ICE)。分母は e180 の 9283 (GL)・rest_0 の 400×9727/391 ≈ 9951 (ICE)
    assert [s['n_h_mol'] for s in sg['scenarios']] == [96, 336] and [s['n_h_mol'] for s in si['scenarios']] == [103, 346], (sg, si)
    assert sg['max_rows_per_mol'] == 110 and abs(sg['min_app_rows_hidden'] - 9283) < 1e-6 and abs(si['min_app_rows_hidden'] - 400 * 9727 / 391) < 1e-6
    assert all(s['p_false_stop'] <= 0.05 for s in sg['scenarios'] + si['scenarios'] + sp['scenarios'])
    # 見込みの線はどれも B2 の上限の内で焼ける (≤ 0.10)
    assert all(R['cap'][k]['status'] == 'bake' for k in CAP_KEYS), R['cap']
    # [rules_add7 C1] 行の群れ (hidden の適用分子 n_h_mol の最大 336、各分子が確率 p_u_mol で行をまとめて全部欠ける、行数は 51〜110 を一様)。
    # 分母は最小の 9283 (R2 の余裕の組み合わせ = 実際より厳しい)。線での誤停止 ≤ 0.05、旧の床 0.005 では大きく超える
    rng = random.Random(125)
    pum, line_gl = sg['p_u_mol'], R['lines']['cov_miss_gl']

    def p_stop(ln, n_mol, tot, pu, n_sim=20000):
        hit = 0
        for _ in range(n_sim):
            miss = sum(rng.randint(51, 110) for _ in range(n_mol) if rng.random() < pu)
            hit += miss / tot > ln
        return hit / n_sim
    ps_new, ps_old = p_stop(line_gl, 336, 9283, pum), p_stop(0.005, 336, 9283, pum)
    ps_cons = p_stop(line_gl, 336, 19343 / 250 * 400, pum)   # lane で整合 (jnp_c1 型の分母) ならさらに下
    assert ps_new <= 0.05 and ps_old > 0.2 and ps_cons <= ps_new + 0.01, (ps_new, ps_old, ps_cons)
    # [rules_add9 R1] (k*+0.5): k* 分子ちょうど最大行数で欠け、分母が最小を 1% 割っても線を越えない
    for f, kk in ((sg, 'cov_miss_gl'), (si, 'cov_miss_ice'), (sp, 'pc_window_miss')):
        ks = max(s['k_star_mol'] for s in f['scenarios'])
        assert ks * f['max_rows_per_mol'] / (f['min_app_rows_hidden'] * 0.99) <= R['lines'][kk], (kk, ks, f)
    # [rules_add8] PC の群れ: hidden 400 分子が各 25 行、分母は最小 (jnp_c1 の 24.6 行/分子 → 9840 行)、各分子が確率 p_u_mol で 25 行をまとめて窓に無い
    line_pc, pup = R['lines']['pc_window_miss'], sp['p_u_mol']

    def p_stop_pc(ln, tot, n_sim=20000, n_mol=N, rows=PC_MAXROWS):
        hit = 0
        for _ in range(n_sim):
            miss = rows * sum(1 for _ in range(n_mol) if rng.random() < pup)
            hit += miss / tot > ln
        return hit / n_sim
    ps_pc_new, ps_pc_old = p_stop_pc(line_pc, sp['min_app_rows_hidden']), p_stop_pc(0.001, sp['min_app_rows_hidden'])
    ps_pc_9990 = p_stop_pc(line_pc, 9990)   # レビュー R1 の例: hidden の PC の行が 10000 を割っても 2 分子では止まらない
    assert 2 * PC_MAXROWS / 9990 <= line_pc and ps_pc_new <= 0.05 and ps_pc_9990 <= 0.05 and ps_pc_old > 0.2 and 0.001 < line_pc <= CAP_OK, \
        (ps_pc_new, ps_pc_9990, ps_pc_old, line_pc)
    # x_mol > 0 で床は下がらない
    m0 = floor_mol(0, 634, [96, 336], 110, 9283)
    m1 = floor_mol(1, 634, [96, 336], 110, 9283)
    assert m1['floor'] >= m0['floor'] and all(sc['p_false_stop'] <= 0.05 for sc in m1['scenarios'] + m0['scenarios']), (m0, m1)
    # [rules_add9 R6] x_mol_any の床は記録だけ (線は x_mol で決まる)
    L6 = json.loads(json.dumps(L)); L6['e180_400']['gl'].update(miss_rows=3, x_mol_any=3); L6['e180_400']['vals']['cov_miss_gl'] = 3 / 9283
    R6 = lines_from(L6)
    assert R6['floor']['cov_miss_gl']['mol_any_record_only']['floor_mol'] >= R6['floor']['cov_miss_gl']['mol']['floor'] and R6['lines'] == lines_from(L6)['lines']
    # [rules_add9 B2] 上限: 配線切れの型 (x ≥ n で cp_upper が 1、または大半の分子が欠ける) は stop、0.10〜0.25 は報告、閾値の境
    Lb = json.loads(json.dumps(L))
    for v in Lb.values():
        v['gl'].update(miss_rows=v['gl']['app_rows'] // 2, x_mol=v['gl']['app_mols'], x_mol_any=v['gl']['app_mols'])
        v['vals']['cov_miss_gl'] = 0.5
    assert lines_from(Lb)['cap']['cov_miss_gl']['status'] == 'stop'
    assert cp_upper(5, 5) == 1.0
    cc = cap_check(dict(cov_miss_gl=0.10, cov_miss_ice=0.100001, pc_window_miss=0.25, flat_frac=0.9))
    assert [cc[k]['status'] for k in CAP_KEYS] == ['bake', 'bake_report', 'bake_report'] and cc['flat_frac']['status'] == 'record_only', cc
    assert cap_check(dict(cov_miss_gl=0.250001, cov_miss_ice=0.0, pc_window_miss=0.0, flat_frac=0.0))['cov_miss_gl']['status'] == 'stop'
    # 線の 4 key がそろう (make_nb・NB の R11 と同じ key)
    assert set(START) == {'cov_miss_gl', 'cov_miss_ice', 'flat_frac', 'pc_window_miss'} and set(R['lines']) == set(START)
    for v in (0.0123456789, 3 / 400, 1e-7, 0.02, 0.035546):
        c = ceil6(v)
        assert c >= v and abs(c * 1e6 - round(c * 1e6)) < 1e-6 and c - v < 1.0001e-6, (v, c)
    print('[p125 lines selftest] ok', json.dumps(dict(projected_lines=R['lines'], cap=R['cap'],
                                                      floor={k: dict(rows=v.get('floor_rows', v['floor']), mol=v.get('mol', {}).get('floor'), floor=v['floor'])
                                                             for k, v in R['floor'].items()},
                                                      mol_scen={k: [(s['n_h_mol'], s['k_star_mol'], round(s['p_false_stop'], 4)) for s in f['scenarios']]
                                                                for k, f in (('gl', sg), ('ice', si), ('pc', sp))},
                                                      p_u_mol=dict(gl=sg['p_u_mol'], ice=si['p_u_mol'], pc=sp['p_u_mol']),
                                                      p_stop_gl_line=ps_new, p_stop_gl_consistent=ps_cons, p_stop_old_0005=ps_old,
                                                      p_stop_pc_line=ps_pc_new, p_stop_pc_9990=ps_pc_9990, p_stop_pc_old_0001=ps_pc_old,
                                                      r6_mol_any=R6['floor']['cov_miss_gl']['mol_any_record_only']), ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    out = os.path.join(EV, 'lines.json')
    assert a.force or not os.path.exists(out), f'{out} が既にある (--force で上書き)'
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import p125_usable
    H, fbl, use = {}, {}, {}
    for ln in LANES6:
        w = os.path.join(SM, ln)
        ok, why = p125_usable.check(w, SMOKE_NB_SHA)   # [rules_add9 R3] 劣化した run (pin で落ちる等) の数字を線に入れない
        use[ln] = why
        assert ok, (ln, 'usable でない run は線に入れない [rules_add9 R3]', why)
        r = json.load(open(os.path.join(w, 'run.json')))
        assert r.get('nb_sha256') == SMOKE_NB_SHA, (ln, 'run の NB が smoke の NB と違う [R16]', r.get('nb_sha256'))
        H[ln] = (r, json.load(open(os.path.join(w, 'kroot/kaggle/working/p125_health.json'))))
        if H[ln][1]['fallback']['n'] > 0:
            fbl[ln] = H[ln][1]['fallback']
    if fbl:   # [rules_add7 r2] 線は fallback 0 の lane で作る前提 (B1)。外れたら規則をその場で決めず司令へ
        print('[p125 lines] 要司令: fallback.n > 0 の lane がある (lines.json は作らない) [rules_add7 r2]', json.dumps(fbl, ensure_ascii=False))
        sys.exit(3)
    L, per = {}, {}
    for ln in LANES6:
        r, h = H[ln]
        assert not h['cap_test'], (ln, 'cap の検査の run は線に入れない')
        c = h['cov']
        assert c['gl_app_rows'] > 0 and c['ice_app_rows'] > 0 and h['multi_mols'] > 0 and h['mols'] > 0 and h['pc_rows_total'] > 0, (ln, '分母 0 (配線切れ)')
        assert h['pc_rows_total'] <= PC_MAXROWS * h['mols'], (ln, 'PC の行が 1 分子 25 行を超える (分子の床の前提) [rules_add8]', h['pc_rows_total'], h['mols'])
        ms = mol_stats(os.path.join(SM, ln, 'kroot/kaggle/working'))
        assert ms['c_mols'] == h['mols'], (ln, 'ctab の分子数が health と違う', ms['c_mols'], h['mols'])
        for k in ('gl', 'ice'):
            assert ms[k]['app_rows'] == c[f'{k}_app_rows'], (ln, k, 'ctab の適用行が health の cov と違う', ms[k]['app_rows'], c)
        fl = max(h['flat_mols'].values())
        vals = dict(cov_miss_gl=h['cov_miss_frac']['gl'], cov_miss_ice=h['cov_miss_frac']['ice'], flat_frac=h['flat_frac'],
                    pc_window_miss=h['pc_window_miss'] / h['pc_rows_total'])
        L[ln] = dict(mols=h['mols'], multi_mols=h['multi_mols'], flat_mols=fl, max_rows_per_mol=ms['max_rows_per_mol'],
                     pc_rows=h['pc_rows_total'], pc_miss=h['pc_window_miss'], fb_n=h['fallback']['n'], fb_elig=h['fallback']['eligible'],
                     gl=dict(app_mols=ms['gl']['app_mols'], app_rows=c['gl_app_rows'], miss_rows=c['gl_app_rows'] - c['gl_app_rows_with_pt'],
                             x_mol=ms['gl']['x_mol'], x_mol_any=ms['gl']['x_mol_any']),
                     ice=dict(app_mols=ms['ice']['app_mols'], app_rows=c['ice_app_rows'], miss_rows=c['ice_app_rows'] - c['ice_app_rows_with_pt'],
                              x_mol=ms['ice']['x_mol'], x_mol_any=ms['ice']['x_mol_any']),
                     vals=vals)
        per[ln] = dict(vals, gl_app_rows=c['gl_app_rows'], ice_app_rows=c['ice_app_rows'], multi_mols=h['multi_mols'], flat_mols=fl, mols=h['mols'],
                       pc_window_miss_n=h['pc_window_miss'], pc_rows_total=h['pc_rows_total'], fallback=h.get('fallback'), nb_sha=r['nb_sha256'][:12],
                       usable=use[ln], mol=ms)
    R = lines_from(L)
    cap = R['cap']
    stop = {k: v for k, v in cap.items() if v['status'] == 'stop'}
    if stop:   # [rules_add9 B2] > 0.25 は lines.json を書かず司令へ
        print('[p125 lines] 要司令: 線が上限 0.25 を超える (lines.json は作らない) [rules_add9 B2]',
              json.dumps(dict(stop=stop, lines=R['lines'], floor={k: v['floor'] for k, v in R['floor'].items()}), ensure_ascii=False))
        sys.exit(3)
    rep = dict(rule='rules.json health_cell.distribution + rules_add6 B2 + rules_add7 C1・r1 + rules_add8 (pc_window_miss も線) + rules_add9 (B1 selftest・B2 上限・R1 (k*+0.5)・R2 余裕・R3 usable・R6 x_mol_any の記録): '
                    'max(6 lane の最大値, 合算の割合 p の n=400 の二項の 99.9% 上端, 床) を 1e-6 で切り上げ。'
                    '床 = max(起点, k*/n_h, (k*_mol + 0.5) × 1 分子の最大行数 / hidden の適用行の最小)、k* は p_u (合算の片側 95% CP 上端) で hidden の誤停止 ≤ 0.05。'
                    'cov 2 つと pc の線は ≤ 0.10 焼く / ≤ 0.25 焼いて報告 / > 0.25 は書かない',
               lanes=LANES6, n=N, per_lane=per, source=f'p125-smoke (NB {SMOKE_NB_SHA[:8]})', **R)
    json.dump(rep, open(out, 'w'), indent=1, ensure_ascii=False)
    print('[p125 lines]', json.dumps(dict(lines=R['lines'], pooled=R['pooled'], floor={k: v['floor'] for k, v in R['floor'].items()},
                                          cap={k: v['status'] for k, v in cap.items()}, checks={k: v['ok'] for k, v in R['checks'].items()}), ensure_ascii=False))
    rp = {k: v['line'] for k, v in cap.items() if v['status'] == 'bake_report'}
    if rp:
        print('[p125 lines] 報告: 線が 0.10 を超える (焼くが返答で報告) [rules_add9 B2]', json.dumps(rp))
    if not all(v['ok'] for v in R['checks'].values()):
        print('[p125 lines] 要司令: NB の固定値の線が同じ規則の床より低い', json.dumps({k: (v['line'], v['rule_floor']) for k, v in R['checks'].items()}))


if __name__ == '__main__':
    main()
