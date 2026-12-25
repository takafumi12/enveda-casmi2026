"""PROP-130 第 2 段の材料の残り (p130-s1b、記述、.venv・CPU)。行・判定・LB の腕・θ は p130-rule・p130-s1 のまま変えない。
保存物 (data/processed/p130/pred/ranks.pkl の rk・GP・ENS) から読み、学び直しは (6) の経路の確かめの seed 7 の 2 本だけ。
  (1) 対比: LB に出す実物どうし (まとめた δ_J+守り − まとめた δ+守り) とその他を D3・D3_tt′ (C1 = J-c1np)・D3_x2a・J-c1np・J-c1x・J-np(c2) で
  (2) has_mh の層 (ctx_lay: 0 = [M+H]+ あり・1 = 負イオンだけ・2 = その他、p117_score.LAYCODE) と w_np (np-examples の構成
      0.768 / 0.107 / 0.125、PROP-115) で重みを付けた D3・D3_tt′
  (3) 4 群 (p126_s0.mol_info の g4) の分子相当 (損・得・正味・1 位の損)
  (4) f* (p127_r1 の定義、2 層 = J-c1np × C2b と test の格子)
  (5) J の兄弟 (Tc ≥ 0.7 で J の主の問いの構造に、p130/q/lane_jsib) の有無で jnp_c1・J-c1np・J-np(c2)・MM2-A
  (6) 経路の確かめ: jnp_c1 (−0.170) と J-c1np (−0.002) は同じ 250 構造。δ・δ_J を seed 7 で学び直し (保存の順位と一致を assert)、
      正解と δ_J の最上位の他の候補の raw の差 (margin) の δ_J − δ を列の群で分解 (pred_contrib)、同じ構造の対で 2 つの panel を比べる
出力: experiments/evidence/p130-s1b/s1b.json (集計だけ)。分子ごとの表は data/processed/p130/s1b/ (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p130_s1b.py
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_fit as J0  # noqa: E402
import p119_score as PS  # noqa: E402
import p124_s0 as S4  # noqa: E402
import p126_s0 as S6  # noqa: E402
import p127_r1 as R1  # noqa: E402

F8 = J0.F8; P = F8.P; FT = F8.FT; PR = P.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-s1b')
OUT = os.path.join(PR, 'p130/s1b')
LANES9 = F8.LANES9
JS = ['j_c1np', 'j_c1x', 'j_np']
SETS = LANES9 + JS
W_NP = {0: 0.768, 1: 0.107, 2: 0.125}
NB, BSEED = 2000, 20261106
T0 = time.time()


def log(*a):
    print(f'[p130 s1b {time.time()-T0:.0f}s]', *a, flush=True)


rr = J0.FT_rr


def ci(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def word(lo, hi):
    return '得' if lo > 0 else '損' if hi < 0 else '読めない'


def fgroup(c):
    b = c[4:] if c.startswith('e1__') else c
    if F8.is_liban(c) or b in ('lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_libmax'):
        return 'lib_analog'
    if b.startswith(('model_views', 'fz', 'fp_')) or b == 'rank_fz':
        return 'fz_fp'
    if b.startswith('fr'):
        return 'frag'
    if b.startswith(('gl', 'ice')):
        return 'glice'
    if b.startswith('A_a'):
        return 'A'
    if b.startswith('ctx'):
        return 'ctx'
    return 'other'


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-s1/s1.json')))
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-rule/rules.json')))
    assert not s1['smoke']
    TL = R['theta']['labels']; isel = TL.index(s1['guard']['theta_sel'])
    assert abs(R['theta']['grid'][isel] - s1['guard']['theta_value']) < 1e-12
    K = pickle.load(open(os.path.join(PR, 'p130/pred/ranks.pkl'), 'rb'))
    rk, GP, ENS, seeds = K['rk'], K['GP'], K['ENS'], K['seeds']
    NS = len(seeds)
    FL = {}
    for l in SETS:
        F = pd.read_parquet(os.path.join(PR, J0.SET_SRC[l] + '.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), l
        FL[l] = F
    Jm = {l: sorted(FL[l].molecule_id.unique()) for l in JS}
    for l in JS:
        assert Jm[l] == K['mids'][l], (l, '分子の並びが ranks.pkl と違う')
    # 9 lane の分子ごと (p119 の表 = 塊 cl つき、p130 の s1_per_mol と行の並びが同じ)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    S1p = pd.read_parquet(os.path.join(PR, 'p130/pred/s1_per_mol.parquet'))
    assert (S1.lane.values == S1p.lane.values).all() and (S1.molecule_id.values == S1p.molecule_id.astype(str).values).all()
    key9 = list(zip(S1.lane, S1.molecule_id))

    # ---- 腕 (8 seed = seed ごとの RR、まとめた C = 1 行)
    def get8(a):
        if a == 'd':
            return lambda sd, l, m: rk[('delta', sd)].get((l, m), 0)
        if a == 'dJ':
            return lambda sd, l, m: rk[('delta_J', sd)].get((l, m), 0)
        if a == 'dJa':
            return lambda sd, l, m: rk[('delta_Ja', sd)].get((l, m), 0)
        if a == 'dg':
            return lambda sd, l, m: GP[('delta', 1, sd, l)][m]
        if a == 'dJg':
            return lambda sd, l, m: GP[('delta_J', isel, sd, l)][m]
    getE = {'dE': lambda l, m: ENS['delta'].get((l, m), 0), 'dJE': lambda l, m: ENS['delta_J'].get((l, m), 0),
            'dJaE': lambda l, m: ENS['delta_Ja'].get((l, m), 0), 'dEg': lambda l, m: ENS['delta+guard'][(l, m)],
            'dJEg': lambda l, m: ENS['delta_J_guard_all'][(isel, l, m)]}
    A8 = ['d', 'dJ', 'dJa', 'dg', 'dJg']
    B5 = S4.bases()
    Jbase = {l: B5[(l, 'v5jp')].reindex(Jm[l]).values for l in ('j_c1np', 'j_c1x')}
    for l in Jbase:
        assert not np.isnan(Jbase[l]).any(), l

    def per(a, keys):
        """(NS', n) の RR"""
        if a in A8:
            g = get8(a)
            return np.array([rr([g(sd, l, m) for l, m in keys]) for sd in seeds])
        if a == 'v5':
            out = []
            for l, m in keys:
                if l in LANES9:
                    out.append(S1.base.values[idx9[(l, m)]])
                elif l in Jbase:
                    out.append(B5[(l, 'v5jp')][m])
                else:
                    return None
            return np.array([out])
        return np.array([rr([getE[a](l, m) for l, m in keys])])
    idx9 = {k: i for i, k in enumerate(key9)}
    ARMS = A8 + list(getE) + ['v5']
    PER9 = {a: per(a, key9) for a in ARMS}
    PERJ = {a: {l: per(a, [(l, m) for m in Jm[l]]) for l in JS} for a in ARMS}
    for a in ARMS:
        S1[a] = PER9[a].mean(0)
    RRJ = {a: {l: (None if PERJ[a][l] is None else PERJ[a][l].mean(0)) for l in JS} for a in ARMS}
    # identity: 保存の s1_per_mol と s1.json
    idc = dict(dJ=float(np.abs(S1.dJ - S1p.delta_J).max()), d=float(np.abs(S1.d - S1p.delta).max()),
               dJEg=float(np.abs(S1.dJEg - S1p['delta_J+guard_ens']).max()), dEg=float(np.abs(S1.dEg - S1p['delta+guard_ens']).max()),
               dJE=float(np.abs(S1.dJE - S1p['delta_J_ens']).max()))
    c0 = PS.contrast(S1, 'dJ', 'd')
    idc['D3_vs_s1'] = float(abs(c0['D3']['d'] - s1['main']['D3']))
    idc['jc1np_vs_s1'] = float(abs((RRJ['dJ']['j_c1np'] - RRJ['d']['j_c1np']).mean() - s1['j']['j_c1np']['delta_J-delta']['d']))
    # PROP-128 の LB の相手 (δ+守りのまとめた C、p128-s1b の dAg) と同じか
    P8 = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet')); P8['molecule_id'] = P8.molecule_id.astype(str)
    assert (P8.lane.values == S1.lane.values).all() and (P8.molecule_id.values == S1.molecule_id.values).all()
    idc['dEg_vs_p128_dAg_n_mismatch'] = int((np.abs(S1.dEg.values - P8.dAg.values) > 1e-12).sum())
    idc['dE_vs_p128_dA_n_mismatch'] = int((np.abs(S1.dE.values - P8.dA.values) > 1e-12).sum())
    log('identity', idc)
    assert max(idc[k] for k in ('dJ', 'd', 'dJEg', 'dEg', 'dJE', 'D3_vs_s1', 'jc1np_vs_s1')) < 1e-9, idc

    half = {}
    for l in SETS:
        half.update({(l, m): h for m, h in F8.half_of(FL[l]).items()})
    clJ = {l: R1.j_clusters(l, Jm[l])[0] for l in ('j_c1np', 'j_c1x')}
    clJ['j_np'] = {m: m for m in Jm['j_np']}

    # ---- (1) 対比
    def jstat(d, cl, seed):
        bb = R1.Boot(cl, seed).mean(d)
        return dict(n=int(len(d)), d=float(np.mean(d)), lo=ci(bb)[0], hi=ci(bb)[1], touched=int((np.asarray(d) != 0).sum())), bb

    def compare(a, b, hs=None):
        X9 = S1 if hs is None else S1[[half[k] in hs for k in key9]]
        X9 = X9.copy(); X9['_d'] = X9[a] - X9[b]
        cells, reps = {}, {}
        for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
            bb, st = PS.boot_cell(X9, cc, '_d'); cells[cc] = st; reps[cc] = bb
        for i, l in enumerate(JS):
            if RRJ[a][l] is None or RRJ[b][l] is None:
                continue
            sel = np.ones(len(Jm[l]), bool) if hs is None else np.array([half[(l, m)] in hs for m in Jm[l]])
            st, bb = jstat((RRJ[a][l] - RRJ[b][l])[sel], np.array([clJ[l][m] for m in Jm[l]])[sel], BSEED + i)
            cells[l] = st; reps[l] = bb
        o = dict(cells=cells)
        fs = (('D3', lambda r: 0.2 * r['C1'] + 0.3 * r['C2a'] + 0.3 * r['C2b']),
              ('D3_tt', lambda r: 0.2 * r['j_c1np'] + 0.3 * r['C2a'] + 0.3 * r['C2b']),
              ('D3_x2a', lambda r: 0.2 * r['C1'] + 0.3 * r['C2b']))
        for nm, f in fs:
            if nm == 'D3_tt' and 'j_c1np' not in cells:
                continue
            nmin = min(len(v) for v in reps.values())          # 層ごとに独立の引き (PS は 4,000 回、J は 2,000 回) → 先頭で揃える
            pt = f({k: v['d'] for k, v in cells.items()}); bb = f({k: v[:nmin] for k, v in reps.items()})
            o[nm] = dict(d=float(pt), lo=ci(bb)[0], hi=ci(bb)[1])
        return o
    PAIRS = {'dJEg-dEg': 'LB に出す実物どうし: まとめた δ_J+守り (θ q50) − まとめた δ+守り (PROP-128 の LB の形)',
             'dJE-dE': 'まとめた δ_J − まとめた δ (守りなし)', 'dJ-d': '8 seed の平均の RR (s1 の主と同じ量、塊の bootstrap だけ = τ なし)',
             'dJg-dg': '8 seed: δ_J+守り − δ+守り', 'dJa-d': '8 seed: δ_Ja − δ', 'dJ-dJa': '8 seed: δ_J − δ_Ja',
             'dJEg-v5': 'まとめた δ_J+守り − v5', 'dEg-v5': 'まとめた δ+守り − v5', 'dJ-v5': '8 seed δ_J − v5', 'd-v5': '8 seed δ − v5'}
    cmp_ = {k: dict(desc=v, all=compare(*k.split('-'))) for k, v in PAIRS.items()}
    for k in ('dJEg-dEg', 'dJg-dg'):
        cmp_[k]['read_half'] = compare(*k.split('-'), hs=(1,))
    log('対比 D3', {k: round(v['all']['D3']['d'], 4) for k, v in cmp_.items()},
        'LB の対の J-c1np', cmp_['dJEg-dEg']['all']['cells'].get('j_c1np'))

    # ---- (2) has_mh の層と w_np の D3
    lay = {}
    for l in SETS:
        g = FL[l].groupby('molecule_id').ctx_lay
        assert (g.nunique() == 1).all(), (l, 'ctx_lay が分子の中で一定でない')
        lay.update({(l, m): int(v) for m, v in g.first().items()})
    S1['lay'] = [lay[k] for k in key9]

    def layer_cells(a, b):
        o = {}
        for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
            s = S1[PS.cell_mask(S1, cc)]
            d = (s[a] - s[b]).values; cl = s.cl.values.astype(str)
            o[cc] = {}
            for k in (0, 1, 2):
                mk = s.lay.values == k
                if mk.sum() == 0:
                    continue
                bb = R1.Boot(cl[mk], BSEED + k).mean(d[mk])
                o[cc][k] = dict(n=int(mk.sum()), d=float(d[mk].mean()), ci=ci(bb), word=word(*ci(bb)), _bb=bb)
        for i, l in enumerate(JS):
            if RRJ[a][l] is None or RRJ[b][l] is None:
                continue
            d = RRJ[a][l] - RRJ[b][l]; ly_ = np.array([lay[(l, m)] for m in Jm[l]]); cl = np.array([clJ[l][m] for m in Jm[l]])
            o[l] = {}
            for k in (0, 1, 2):
                mk = ly_ == k
                if mk.sum() == 0:
                    continue
                bb = R1.Boot(cl[mk], BSEED + 10 * i + k).mean(d[mk])
                o[l][k] = dict(n=int(mk.sum()), d=float(d[mk].mean()), ci=ci(bb), word=word(*ci(bb)), _bb=bb)
        # w_np で重みを付けた層の値 (居る層だけで正規化)
        wcell = {}
        for c, ks in o.items():
            w = np.array([W_NP[k] for k in ks]); w = w / w.sum()
            pt = float(sum(wi * ks[k]['d'] for wi, k in zip(w, ks))); bb = sum(wi * ks[k]['_bb'] for wi, k in zip(w, ks))
            wcell[c] = dict(d=pt, ci=ci(bb), layers=list(ks), _bb=bb)
        wd = {}
        for nm, cs in (('D3', ('C1', 'C2a', 'C2b')), ('D3_tt', ('j_c1np', 'C2a', 'C2b'))):
            if not all(c in wcell for c in cs):
                continue
            ws = (0.2, 0.3, 0.3)
            pt = sum(w_ * wcell[c]['d'] for w_, c in zip(ws, cs)); bb = sum(w_ * wcell[c]['_bb'] for w_, c in zip(ws, cs))
            wd[nm] = dict(d=float(pt), ci=ci(bb), word=word(*ci(bb)))
        strip = lambda x: {k: {kk: vv for kk, vv in v.items() if kk != '_bb'} for k, v in x.items()}  # noqa: E731
        return dict(layers={c: {str(k): {kk: vv for kk, vv in v.items() if kk != '_bb'} for k, v in ks.items()} for c, ks in o.items()},
                    w_np_cell=strip(wcell), w_np=wd)
    lay_res = {k: layer_cells(*k.split('-')) for k in ('dJEg-dEg', 'dJ-d', 'dJE-dE', 'dJEg-v5', 'dEg-v5')}
    comp = {c: {str(k): int(v) for k, v in pd.Series(S1.lay[PS.cell_mask(S1, c)]).value_counts().sort_index().items()} for c in ('C1', 'C2a', 'C2b', 'jnp_c1')}
    comp.update({l: {str(k): int(v) for k, v in pd.Series([lay[(l, m)] for m in Jm[l]]).value_counts().sort_index().items()} for l in JS})
    log('has_mh', {k: {c: {kk: round(vv['d'], 4) for kk, vv in v.items()} for c, v in r['layers'].items() if c in ('C2b', 'j_c1np')} for k, r in lay_res.items()},
        'w_np', {k: r['w_np'] for k, r in lay_res.items()})

    # ---- (3) 4 群
    MI = {l: S6.mol_info(FL[l]) for l in SETS}
    KEYS = {'j_c1np': [('j_c1np', m) for m in Jm['j_c1np']], 'j_c1x': [('j_c1x', m) for m in Jm['j_c1x']],
            'j_np': [('j_np', m) for m in Jm['j_np']]}
    for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
        s = S1[PS.cell_mask(S1, cc)]
        KEYS[{'C1': 'MM2-A_C1'}.get(cc, cc)] = list(zip(s.lane, s.molecule_id))

    def four(a, b, keys):
        pa, pb = per(a, keys), per(b, keys)
        if pa is None or pb is None:
            return None
        ns = max(pa.shape[0], pb.shape[0])
        pa = np.broadcast_to(pa, (ns, len(keys))); pb = np.broadcast_to(pb, (ns, len(keys)))
        g4 = np.array([MI[l].g4.get(m) for l, m in keys]); assert all(x is not None for x in g4)
        d = pa - pb
        o = dict(n_mol=len(keys), net=float(d.sum() / ns), loss=float(d[d < 0].sum() / ns), gain=float(d[d > 0].sum() / ns),
                 top1_loss=float(d[(d < 0) & (pb == 1.0)].sum() / ns), groups={})
        for g in S6.G4:
            mk = np.broadcast_to(g4 == g, d.shape)
            x = d[mk]; bx = pb[mk]
            o['groups'][g] = dict(n_mol=int((g4 == g).sum()), net=float(x.sum() / ns), loss=float(x[x < 0].sum() / ns),
                                  gain=float(x[x > 0].sum() / ns), top1_loss=float(x[(x < 0) & (bx == 1.0)].sum() / ns))
        assert abs(sum(v['net'] for v in o['groups'].values()) - o['net']) < 1e-9
        return o
    fourres = {}
    for pk in ('dJ-d', 'dJEg-dEg', 'dJ-v5', 'd-v5', 'dJEg-v5', 'dEg-v5'):
        a, b = pk.split('-')
        fourres[pk] = {c: four(a, b, k) for c, k in KEYS.items()}
        fourres[pk] = {c: v for c, v in fourres[pk].items() if v is not None}
    # 検算: 正味 / 分子数 = 対比の層の点
    chk4 = {}
    for c, cn in (('j_c1np', 'j_c1np'), ('MM2-A_C1', 'C1'), ('C2b', 'C2b'), ('jnp_c1', 'jnp_c1')):
        chk4[c] = abs(fourres['dJEg-dEg'][c]['net'] / fourres['dJEg-dEg'][c]['n_mol'] - cmp_['dJEg-dEg']['all']['cells'][cn]['d'])
    log('4 群の検算', chk4)
    assert max(chk4.values()) < 1e-9, chk4

    # ---- (4) f*
    def fstar_tab(a):
        L = {}
        for cc in ('C2a', 'C2b'):
            s = S1[PS.cell_mask(S1, cc)]
            L[cc] = (s[a].values - s.base.values, s.cl.values.astype(str))
        for l in ('j_c1np', 'j_c1x'):
            L[l] = (RRJ[a][l] - Jbase[l], np.array([clJ[l][m] for m in Jm[l]]))
        pt = {k: float(v[0].mean()) for k, v in L.items()}
        bd = {k: R1.Boot(v[1], 20261104 + i).mean(v[0]) for i, (k, v) in enumerate(L.items())}
        o = dict(layer={k: dict(d=pt[k], ci=R1.ci(bd[k]), n=int(len(L[k][0]))) for k in L})
        c1 = {'c1np': (pt['j_c1np'], bd['j_c1np']), 'jmean': ((pt['j_c1np'] + pt['j_c1x']) / 2, (bd['j_c1np'] + bd['j_c1x']) / 2)}
        for cn, (p1, b1) in c1.items():
            o[f'two_layer|{cn}|c2b'] = dict(pt=float(R1.fstar(p1, pt['C2b'])), ci=R1.ci(R1.fstar(b1, bd['C2b'])))
            for f3 in R1.F3S:
                for r in R1.RS:
                    p2 = r * pt['C2a'] + (1 - r) * pt['C2b']; b2 = r * bd['C2a'] + (1 - r) * bd['C2b']
                    o[f'test|{cn}|f3={f3}|r={r}'] = dict(pt=float(R1.fstar(p1, p2, 1 - f3)), ci=R1.ci(R1.fstar(b1, b2, 1 - f3)))
        return o
    fst = {a: fstar_tab(a) for a in ('d', 'dg', 'dJ', 'dJg', 'dE', 'dEg', 'dJE', 'dJEg')}
    f128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1b/s1b.json')))['fstar']
    idc['fstar_d_vs_p128'] = float(abs(fst['d']['two_layer|c1np|c2b']['pt'] - f128['d']['all']['two_layer|c1np|c2b']['pt']))
    log('f* 2 層', {a: (round(v['two_layer|c1np|c2b']['pt'], 3), [round(x, 3) for x in v['two_layer|c1np|c2b']['ci']]) for a, v in fst.items()},
        'p128 の d との差', idc['fstar_d_vs_p128'])

    # ---- (5) J の兄弟
    LJ = pd.read_parquet(os.path.join(PR, 'p130/q/lane_jsib.parquet')); LJ['molecule_id'] = LJ.molecule_id.astype(str)
    sib9 = dict(zip(zip(LJ.lane, LJ.molecule_id), LJ.jsib07.astype(bool)))
    S1['jsib'] = [bool(sib9.get(k, False)) for k in key9]
    miss9 = int(sum(k not in sib9 for k in key9))
    tk = lambda l: FL[l][FL[l].y].assign(k=lambda d: d.mkey.fillna('#' + d.key)).groupby('molecule_id').k.min()  # noqa: E731
    kj = tk('jnp_c1'); sib_k = {kj[m]: sib9[('jnp_c1', m)] for m in kj.index}
    sibJ = {}
    for l in ('j_c1np', 'j_np'):
        k_ = tk(l)
        sibJ[l] = {m: sib_k.get(k_.get(m)) for m in Jm[l]}
    n_unmapped = {l: int(sum(v is None for v in d.values())) for l, d in sibJ.items()}

    def sib_tab(a, b):
        o = {}
        for cc in ('C1', 'jnp_c1'):
            s = S1[PS.cell_mask(S1, cc)]
            d = (s[a] - s[b]).values; cl = s.cl.values.astype(str); sb = s.jsib.values
            o[cc] = {}
            for nm, mk in (('sib', sb), ('nosib', ~sb)):
                if mk.sum() == 0:
                    continue
                bb = R1.Boot(cl[mk], BSEED).mean(d[mk])
                o[cc][nm] = dict(n=int(mk.sum()), d=float(d[mk].mean()), ci=ci(bb), word=word(*ci(bb)))
        for l in ('j_c1np', 'j_np'):
            d = RRJ[a][l] - RRJ[b][l]; sb = np.array([sibJ[l][m] is True for m in Jm[l]]); cl = np.array([clJ[l][m] for m in Jm[l]])
            o[l] = {}
            for nm, mk in (('sib', sb), ('nosib', ~sb)):
                bb = R1.Boot(cl[mk], BSEED).mean(d[mk])
                o[l][nm] = dict(n=int(mk.sum()), d=float(d[mk].mean()), ci=ci(bb), word=word(*ci(bb)))
        return o
    sib_res = dict(n_lane_missing=miss9, n_unmapped=n_unmapped, **{k: sib_tab(*k.split('-')) for k in ('dJ-d', 'dJEg-dEg')})
    log('J の兄弟', {k: v for k, v in sib_res['dJ-d'].items()})

    # ---- (6) 経路の確かめ (jnp_c1 と J-c1np)
    path = path_check(rk, FL, MI)
    res = dict(prop='PROP-130', stage='p130-s1b', note='記述 (行・判定・LB の腕・θ は p130-rule・p130-s1 のまま)。まとめた C は ranks.pkl の ENS',
               theta=dict(delta_J=s1['guard']['theta_value'], label=TL[isel]), identity=idc, compare=cmp_, adduct=dict(composition=comp, w_np=W_NP, by_pair=lay_res),
               four=fourres, fstar=fst, jsib=sib_res, path=path)
    json.dump(res, open(os.path.join(EV, 's1b.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    S1[['lane', 'molecule_id', 'panel', 'layer', 'cl', 'lay', 'jsib', 'base'] + [a for a in ARMS if a != 'v5']].to_parquet(os.path.join(OUT, 'per_mol9.parquet'))
    log('s1b.json を書いた')


def path_check(rk, FL, MI):
    B = J0.build()
    F_D, mv, X, sel, isH = B['F_D'], B['mv_d'], B['X'], B['sel'], B['isH']
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-rule/rules.json')))
    sd = 7
    grp = {c: fgroup(c) for c in F_D}
    G = sorted(set(grp.values()))
    models = {}
    for a, rows in (('delta', isH), ('delta_J', sel['delta_J'])):
        T = X[rows].reset_index(drop=True)
        models[a] = F8.train(T, F_D, mv, sd, R['arms'][a]['n_trees'])
    out = dict(seed=sd, groups={g: int(sum(v == g for v in grp.values())) for g in G})
    tabs = {}
    for l in ('jnp_c1', 'j_c1np'):
        F = FL[l]
        rec = {}
        for a, bst in models.items():
            pr = bst.predict(F[F_D]); t = FT.ranks(F, pr)
            mids = sorted(F.molecule_id.unique())
            got = t.reindex(mids).fillna(0).astype(int).values
            ref = np.array([rk[(a, sd)].get((l, m), 0) for m in mids])
            assert (got == ref).all(), (l, a, '学び直しの順位が保存と違う', int((got != ref).sum()))
            rec[a] = dict(pr=pr, raw=bst.predict(F[F_D], raw_score=True), C=bst.predict(F[F_D], pred_contrib=True))
        # δ_J の並び (同点は A_a の順位、metric key の重複を除く) で正解の行と最上位の他の候補の行
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=rec['delta_J']['pr'], a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              y=F.y.values, i=np.arange(len(F))))
        D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
        ti = D[D.y].groupby('m').i.first(); wi = D[~D.y].groupby('m').i.first()
        mids = sorted(set(ti.index) & set(wi.index))
        t_, w_ = ti.reindex(mids).values, wi.reindex(mids).values
        row = pd.DataFrame(dict(molecule_id=mids))
        for a in models:
            C = rec[a]['C'][:, :-1]
            dc = C[t_] - C[w_]                                       # (n, 150): 正解 − 相手 の寄与
            row[f'margin_{a}'] = rec[a]['raw'][t_] - rec[a]['raw'][w_]
            for g in G:
                row[f'{a}|{g}'] = dc[:, [grp[c] == g for c in F_D]].sum(1)
            if a == 'delta_J':
                dJ = dc
            else:
                dD = dc
        row['dmargin'] = row.margin_delta_J - row.margin_delta
        for g in G:
            row[f'd|{g}'] = row[f'delta_J|{g}'] - row[f'delta|{g}']
        assert np.allclose(row[[f'd|{g}' for g in G]].sum(axis=1), row.dmargin, atol=1e-6)
        row['g4'] = row.molecule_id.map(MI[l].g4)
        row['key'] = row.molecule_id.map(F[F.y].assign(k=lambda d: d.mkey.fillna('#' + d.key)).groupby('molecule_id').k.min())
        assert row.key.notna().all() and row.key.is_unique, (l, '正解の key が分子ごとに一意でない')
        row['r_d'] = [rk[('delta', sd)].get((l, m), 0) for m in mids]; row['r_dJ'] = [rk[('delta_J', sd)].get((l, m), 0) for m in mids]
        # 列ごとの margin の差 (正解 − 相手) の δ_J − δ
        row_f = pd.DataFrame(dJ - dD, columns=F_D); row_f['molecule_id'] = mids
        # 正解の行の特徴の水準
        tv = F.iloc[t_][F_D].reset_index(drop=True); tv['molecule_id'] = mids
        tabs[l] = (row, row_f, tv)
        lost = (row.r_d == 1) & (row.r_dJ != 1)
        o = dict(n=len(row), n_lost1=int(lost.sum()), n_gain1=int(((row.r_d != 1) & (row.r_dJ == 1)).sum()),
                 g4={g: int(v) for g, v in row.g4.value_counts().items()})
        for nm, mk in (('all', np.ones(len(row), bool)), ('both', (row.g4 == 'both').values), ('lost1', lost.values)):
            x = row[mk]
            o[nm] = dict(n=int(mk.sum()), dmargin=float(x.dmargin.mean()), margin_delta=float(x.margin_delta.mean()),
                         margin_delta_J=float(x.margin_delta_J.mean()), by_group={g: float(x[f'd|{g}'].mean()) for g in G})
        out[l] = o
    # 同じ構造の対 (正解の metric key) で 2 つの panel を比べる
    ra, rb = tabs['jnp_c1'][0].set_index('key'), tabs['j_c1np'][0].set_index('key')
    ks = sorted(set(ra.index) & set(rb.index))
    pa, pb = ra.loc[ks], rb.loc[ks]
    both2 = ((pa.g4 == 'both') & (pb.g4 == 'both')).values
    cross = pd.crosstab(pa.g4.values, pb.g4.values).to_dict()
    o = dict(n_pairs=len(ks), g4_cross={str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in cross.items()})
    for nm, mk in (('all', np.ones(len(ks), bool)), ('both_in_both', both2)):
        o[nm] = dict(n=int(mk.sum()), dmargin_jnp=float(pa.dmargin.values[mk].mean()), dmargin_jc1np=float(pb.dmargin.values[mk].mean()),
                     lost1_jnp=int(((pa.r_d == 1) & (pa.r_dJ != 1)).values[mk].sum()), lost1_jc1np=int(((pb.r_d == 1) & (pb.r_dJ != 1)).values[mk].sum()),
                     margin_delta_jnp=float(pa.margin_delta.values[mk].mean()), margin_delta_jc1np=float(pb.margin_delta.values[mk].mean()),
                     by_group_diff={g: float((pa[f'd|{g}'].values - pb[f'd|{g}'].values)[mk].mean()) for g in G})
    # 列ごと: 対の差 (jnp − jc1np) の dmargin への寄与の上位 12 と、その列の正解の水準 (両 panel と学習の問いの層ごと)
    fa = tabs['jnp_c1'][1].set_index(pd.Index(tabs['jnp_c1'][0].key.astype(object).to_numpy())).loc[ks]; fb = tabs['j_c1np'][1].set_index(pd.Index(tabs['j_c1np'][0].key.astype(object).to_numpy())).loc[ks]
    F_D_ = [c for c in fa.columns if c != 'molecule_id']
    dif = (fa[F_D_].values - fb[F_D_].values)[both2].mean(0)
    top = np.argsort(dif)[:12]
    va = tabs['jnp_c1'][2].set_index(pd.Index(tabs['jnp_c1'][0].key.astype(object).to_numpy())).loc[ks]; vb = tabs['j_c1np'][2].set_index(pd.Index(tabs['j_c1np'][0].key.astype(object).to_numpy())).loc[ks]
    Ty = X[sel['delta_J'] & X.y.values]
    lvl = {}
    for j in top:
        c = F_D_[j]
        lvl[c] = dict(group=fgroup(c), contrib_diff=float(dif[j]), med_jnp=float(np.nanmedian(va[c].values[both2])), med_jc1np=float(np.nanmedian(vb[c].values[both2])),
                      frac_diff=float(np.mean(~np.isclose(va[c].values[both2], vb[c].values[both2], equal_nan=True))),
                      train_truth_med={ln: float(np.nanmedian(g[c].values)) for ln, g in Ty.groupby('lane')})
    o['top_feats'] = lvl
    out['pair'] = o
    for l in tabs:
        tabs[l][0].to_parquet(os.path.join(OUT, f'path_{l}.parquet'))
    log('経路', {l: {k: out[l][k] for k in ('n_lost1', 'n_gain1')} | {'both_dm': round(out[l]['both']['dmargin'], 3)} for l in ('jnp_c1', 'j_c1np')},
        '対', {k: o[k] for k in ('n_pairs',)}, o['both_in_both'])
    return out


if __name__ == '__main__':
    main()
