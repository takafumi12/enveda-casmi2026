"""PROP-128 第 2 段の材料の残り (p128-s1b、記述、.venv・CPU)。行・判定・θ は変えない (p128-rule 凍結、p128-s1 の後)。
  (1) 4 群 (正解が e1 の 1 位か × lib の 1 位か、p126_s0.mol_info) の分子相当 (損・得・正味・1 位の損) を J-c1np・J-c1x・MM2-A・C2a・C2b・jnp_c1 で
  (2) f* (腕が v5 と並ぶ C1 の割合、p127_r1 の定義と塊 bootstrap): 2 層 (C1 = J-c1np か J の平均、C2 = C2b) と test の格子 (f3 × r)
  (3) P10: 救う対象 (p128-g0 の定義、C2b の 496 分子) と救う対象でない C2b での δ − β″_abs の RR
  (4) LB に出す実物どうし: まとめた C (8 seed の確率の平均で並べ、raw の平均で守りの差) で δ+守り (θ = 1.954) − β″_abs+守り (θ = 1、PROP-127)、
      δ − β″_abs、δ+守り − v5 などを D3・D3_tt・D3_x2a (C2a 抜き)・G_C1・J-c1np・J-c1x で
  (5) jnp_c1 の δ − β″_abs (−0.263) の内訳 = 対象の分子の量 × 1 分子あたりの影響 (1 位を失った・得た・他)、δ の順位の落ち方、守りで戻る分
腕: 8 seed (p128/pred/ranks.pkl の δ・δ+守り q50・β″_abs) と、まとめた C (δ を rules の木の数で学び直し、β″_abs は P.F_ABS・193 本で学び直す。
    どちらも seed ごとの順位が保存の ranks と全分子一致を assert = identity)。β″_abs+守りのまとめた C は p127/c0/per_mol.parquet と突き合わせる。
基準: J = v5_J−′ (p124/v5jp)、9 lane = v5 (p119/s1_per_mol_final の base)。
出力: experiments/evidence/p128-s1b/s1b.json (集計だけ)、分子ごとの表は data/processed/p128/s1b/ (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p128_s1b.py
"""
import json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as Q  # noqa: E402  (P.FEAT120 = p128/feat に差し替わる)
import p119_score as PS  # noqa: E402
import p124_s0 as S4  # noqa: E402
import p126_s0 as S6  # noqa: E402
import p127_r1 as R1  # noqa: E402
from c127.guard import ranked_table, guard  # noqa: E402

P, FT, PR = Q.P, Q.FT, Q.PR
EV = os.path.join(ROOT, 'experiments/evidence/p128-s1b')
OUT = os.path.join(PR, 'p128/s1b')
LANES9, SETS = Q.LANES9, Q.LANES9 + ['j_c1np', 'j_c1x']
MM2A = ['mm2a_0', 'mm2a_1', 'mm2a_2']
C2B = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
SEEDS = P.SEEDS8; NS = len(SEEDS)
TH_B = 1.0                              # PROP-127 の β″_abs+守り
NB, BSEED = 2000, 20261104
T0 = time.time()


def log(*a):
    print(f'[p128 s1b {time.time()-T0:.0f}s]', *a, flush=True)


def tpos_of(Rt, mids):
    t = Rt[Rt.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def b2_tables():
    """β″_abs の採点の表 (p126_s0.load_lanes と同じ: p120/feat + A′ の差し替え (jnp_c1 を除く)、J は p122・p123 の featc)"""
    FL = {}
    for l in SETS:
        if l == 'j_c1np':
            F = pd.read_parquet(P.JC1NP)
        elif l == 'j_c1x':
            F = pd.read_parquet(P.JC1X)
        else:
            F = pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'))
            F['molecule_id'] = F.molecule_id.astype(str)
            if l != 'jnp_c1':
                F, _ = P.aprime_swap(F, l)
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
        FL[l] = F.reset_index(drop=True)
    return FL


def agg_arm(name, FL, models, feats, rk_saved, theta, drop_opts=(True, False)):
    """seed ごとの順位が保存の ranks と一致を assert し、まとめた C (s̄・r̄) の守りなし・守りありの正解の位置を返す"""
    pos, tabs, mism = {}, {}, {}
    for l, F in FL.items():
        pr = np.array([b.predict(F[feats]) for b in models]); rw = np.array([b.predict(F[feats], raw_score=True) for b in models])
        n_bad = 0
        for i, sd in enumerate(SEEDS):
            t = FT.ranks(F, pr[i])
            mids = sorted(F.molecule_id.unique())
            got = t.reindex(mids).fillna(0).astype(int).values
            ref = np.array([rk_saved[sd].get((l, m), 0) for m in mids])
            n_bad += int((got != ref).sum())
        mism[l] = n_bad
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr.mean(0), r=rw.mean(0), a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values, i=np.arange(len(F))))
        mids = sorted(F.molecule_id.unique())
        for dn in drop_opts:
            Rt = ranked_table(D, drop_nosmiles=dn)
            Xg, info = guard(Rt, theta)
            pos[(dn, 'c', l)] = dict(zip(mids, tpos_of(Rt, mids)))
            pos[(dn, 'g', l)] = dict(zip(mids, tpos_of(Xg, mids)))
            pos[(dn, 'fire', l)] = info.fire.reindex(mids).fillna(False).astype(bool).to_dict()
            if dn:
                tabs[l] = (Rt, Xg)
    log(name, 'まとめた C 済み、seed ごとの順位の不一致', sum(mism.values()))
    assert sum(mism.values()) == 0, (name, 'seed ごとの順位が保存の ranks と違う', mism)
    return pos, tabs


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    R = json.load(open(os.path.join(Q.EVR, 'rules.json')))
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))
    th_d = float(s1['guard']['theta_value']); isel = R['theta']['labels'].index(s1['guard']['theta_sel'])
    assert abs(th_d - R['theta']['grid'][isel]) < 1e-12
    K = pickle.load(open(os.path.join(PR, 'p128/pred/ranks.pkl'), 'rb'))
    rk, GP = K['rk'], K['GP']
    X, base, cnt = P.h_table()
    assert cnt == R['train']['queries']['base']
    FLd = {}
    for l in SETS:
        F = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        FLd[l] = F
    FLb = b2_tables()
    for l in SETS:   # 行の順・key が同じ (p128-table の assert の再確認)
        assert (FLd[l].molecule_id.values == FLb[l].molecule_id.values).all() and (FLd[l].key.values == FLb[l].key.values).all(), l
    # ---- まとめた C
    c = R['arms']['delta']
    T = X[{'base': base, 'base_qp': base & X.use & X.in_pos}[c['rows']]].reset_index(drop=True)
    md = [Q.train(T, c['feats'], c['mono'], sd, c['n_trees']) for sd in SEEDS]
    posd, tabd = agg_arm('δ', FLd, md, c['feats'], {sd: rk[('delta', sd)] for sd in SEEDS}, th_d)
    Tb = X[base].reset_index(drop=True)
    mb = [P.train(Tb, P.F_ABS, sd, R['arms']['b2_abs']['n_trees']) for sd in SEEDS]
    posb, tabb = agg_arm('β″_abs', FLb, mb, P.F_ABS, {sd: rk[('b2_abs', sd)] for sd in SEEDS}, TH_B)
    # PROP-127 の c0 (β″_abs のまとめた C + θ = 1) と突き合わせ
    C7 = pd.read_parquet(os.path.join(PR, 'p127/c0/per_mol.parquet')); C7['molecule_id'] = C7.molecule_id.astype(str)
    p127chk = {}
    for dn in (True, False):
        bc = np.array([posb[(dn, 'c', l)][m] for l, m in zip(C7.lane, C7.molecule_id)])
        bg = np.array([posb[(dn, 'g', l)][m] for l, m in zip(C7.lane, C7.molecule_id)])
        t7c = np.where((C7.tpos_c >= 1) & (C7.tpos_c <= 25), C7.tpos_c, 0); t7g = np.where((C7['tpos_1'] >= 1) & (C7['tpos_1'] <= 25), C7['tpos_1'], 0)
        p127chk[f'drop_nosmiles={dn}'] = dict(n=int(len(C7)), mismatch_c=int((bc != t7c).sum()), mismatch_g=int((bg != t7g).sum()))
    log('p127 c0 との突き合わせ', p127chk)
    DN = True   # 提出の NB と同じ (SMILES の無い行を除く)
    assert p127chk['drop_nosmiles=True']['mismatch_g'] == 0, ('β″_abs+守りのまとめた C が p127 c0 と違う', p127chk)

    # ---- 分子ごとの RR の表 (9 lane = S1、J = 別)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    B = S4.bases()
    Jm = {l: sorted(FLd[l].molecule_id.unique()) for l in ('j_c1np', 'j_c1x')}
    Jbase = {l: B[(l, 'v5jp')].reindex(Jm[l]).values for l in Jm}
    for l in Jm:
        assert not np.isnan(Jbase[l]).any(), l

    def seed_rr(get, keys):
        return np.array([FT.rr([get(sd, k) for k in keys]) for sd in SEEDS])     # (8, n)
    ARMS_S = {'d': lambda sd, k: rk[('delta', sd)].get(k, 0), 'dg': lambda sd, k: GP[(isel, sd, k[0])][k[1]],
              'b': lambda sd, k: rk[('b2_abs', sd)].get(k, 0)}
    ARMS_A = {'dA': (posd, 'c'), 'dAg': (posd, 'g'), 'bA': (posb, 'c'), 'bAg': (posb, 'g')}
    key9 = list(zip(S1.lane, S1.molecule_id))
    base9 = dict(zip(key9, S1.base.values))
    PER9 = {a: seed_rr(f, key9) for a, f in ARMS_S.items()}
    PERJ = {a: {l: seed_rr(f, [(l, m) for m in Jm[l]]) for l in Jm} for a, f in ARMS_S.items()}
    for a, per in PER9.items():
        S1[a] = per.mean(0)
    RRJ = {a: {l: PERJ[a][l].mean(0) for l in Jm} for a in ARMS_S}
    for a, (pp, w) in ARMS_A.items():
        S1[a] = FT.rr([pp[(DN, w, l)][m] for l, m in key9])
        RRJ[a] = {l: FT.rr([pp[(DN, w, l)][m] for m in Jm[l]]) for l in Jm}
    RRJ['v5'] = Jbase; S1['v5'] = S1.base
    # 検算: s1 の δ − β″_abs と同じ値
    cchk = PS.contrast(S1, 'd', 'b')
    assert abs(cchk['D3']['d'] - s1['vs']['delta-b2_abs']['D3']) < 1e-9 and abs(cchk['jnp_c1']['d'] - s1['vs']['delta-b2_abs']['jnp_c1']['d']) < 1e-9
    half_d = {}
    for l in SETS:
        half_d.update({(l, m): h for m, h in Q.half_of(FLd[l]).items()})

    # ---- (4) 対比 (LB に出す実物どうし + 参照)
    def jboot(d, seed):
        d = np.asarray(d, float)
        return d[np.random.default_rng(seed).integers(0, len(d), size=(NB, len(d)))].mean(1)

    def compare(a, b, hs=None):
        """a − b。9 lane は PS.contrast (層ごとの塊の bootstrap)、J は分子の bootstrap。hs = 半分の絞り (None = 全分子)"""
        X9 = S1 if hs is None else S1[[half_d[k] in hs for k in key9]]
        X9 = X9.copy(); X9['_d'] = X9[a] - X9[b]
        cells, reps = {}, {}
        for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
            bb, st = PS.boot_cell(X9, cc, '_d'); cells[cc] = st; reps[cc] = bb
        for i, l in enumerate(Jm):
            sel = np.ones(len(Jm[l]), bool) if hs is None else np.array([half_d[(l, m)] in hs for m in Jm[l]])
            d = (RRJ[a][l] - RRJ[b][l])[sel]
            bb = jboot(d, BSEED + i); reps[l] = bb
            cells[l] = dict(n=int(len(d)), d=float(d.mean()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)),
                            touched=int((d != 0).sum()))
        o = dict(cells=cells)
        for nm, f in (('D3', lambda r: 0.2 * r['C1'] + 0.3 * r['C2a'] + 0.3 * r['C2b']),
                      ('D3_tt', lambda r: 0.2 * (r['j_c1np'] + r['j_c1x']) / 2 + 0.3 * r['C2a'] + 0.3 * r['C2b']),
                      ('D3_x2a', lambda r: 0.2 * r['C1'] + 0.3 * r['C2b'])):
            pt = f({k: v['d'] for k, v in cells.items()}); bb = f(reps)
            o[nm] = dict(d=float(pt), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)))
        return o
    PAIRS = {'dAg-bAg': ('dAg', 'bAg', 'LB に出す実物どうし: δ+守り (θ 1.954) − β″_abs+守り (θ 1、PROP-127)'),
             'dA-bA': ('dA', 'bA', 'まとめた δ − まとめた β″_abs'),
             'dAg-v5': ('dAg', 'v5', 'δ+守り − v5'), 'dA-v5': ('dA', 'v5', 'まとめた δ − v5'),
             'bAg-v5': ('bAg', 'v5', '参照: β″_abs+守り − v5 (PROP-127 の LB の実物)'), 'bA-v5': ('bA', 'v5', '参照: まとめた β″_abs − v5'),
             'dAg-dA': ('dAg', 'dA', '守りの効き (まとめた δ)'), 'bAg-bA': ('bAg', 'bA', '守りの効き (まとめた β″_abs)'),
             'd-b': ('d', 'b', '8 seed の平均の RR (s1 の主と同じ量)'), 'dg-b': ('dg', 'b', '8 seed: δ+守り q50 − β″_abs')}
    cmp_ = {k: dict(desc=v[2], all=compare(v[0], v[1])) for k, v in PAIRS.items()}
    # 守りの腕どうしは読む半分も (δ の守りは正解の key の半分 1 で読む。β″_abs の θ = 1 は PROP-126 の選ぶ半分 = crc32(molecule_id) の 0 で選んだ)
    for k in ('dAg-bAg', 'dAg-v5', 'dAg-dA'):
        cmp_[k]['read_half_delta'] = compare(PAIRS[k][0], PAIRS[k][1], hs=(1,))
    fire = {nm: dict(all=float(np.mean([v for (dn, w, l), d in pp.items() if dn == DN and w == 'fire' for v in d.values()])),
                     j_c1np=float(np.mean(list(pp[(DN, 'fire', 'j_c1np')].values()))))
            for nm, pp in (('dAg', posd), ('bAg', posb))}
    log('対比', {k: round(v['all']['D3']['d'], 4) for k, v in cmp_.items()})

    # ---- (2) f*
    clJ = {l: R1.j_clusters(l, Jm[l])[0] for l in Jm}

    def layers_for(a, hs, half):
        L = {}
        for cc in ('C2a', 'C2b'):
            mk = PS.cell_mask(S1, cc); s = S1[mk]
            sel = np.ones(len(s), bool) if hs is None else np.array([half(l, m) in hs for l, m in zip(s.lane, s.molecule_id)])
            L[cc] = (s[a].values[sel] - s.base.values[sel], s.cl.values.astype(str)[sel])
        for l in Jm:
            sel = np.ones(len(Jm[l]), bool) if hs is None else np.array([half(l, m) in hs for m in Jm[l]])
            L[l] = ((RRJ[a][l] - Jbase[l])[sel], np.array([clJ[l][m] for m in Jm[l]])[sel])
        return L

    def fstar_tab(a, hs, half):
        L = layers_for(a, hs, half)
        pt = {k: float(v[0].mean()) for k, v in L.items()}
        bd = {k: R1.Boot(v[1], BSEED + i).mean(v[0]) for i, (k, v) in enumerate(L.items())}
        o = dict(layer={k: dict(d=pt[k], ci=R1.ci(bd[k]), n=int(len(L[k][0]))) for k in L})
        c1 = {'c1np': (pt['j_c1np'], bd['j_c1np']), 'jmean': ((pt['j_c1np'] + pt['j_c1x']) / 2, (bd['j_c1np'] + bd['j_c1x']) / 2)}
        for cn, (p1, b1) in c1.items():
            o[f'two_layer|{cn}|c2b'] = dict(pt=float(R1.fstar(p1, pt['C2b'])), ci=R1.ci(R1.fstar(b1, bd['C2b'])))
            for f3 in R1.F3S:
                for r in R1.RS:
                    p2 = r * pt['C2a'] + (1 - r) * pt['C2b']; b2 = r * bd['C2a'] + (1 - r) * bd['C2b']
                    o[f'test|{cn}|f3={f3}|r={r}'] = dict(pt=float(R1.fstar(p1, p2, 1 - f3)), ci=R1.ci(R1.fstar(b1, b2, 1 - f3)))
        return o
    hd = lambda l, m: half_d[(l, m)]
    hm = lambda l, m: zlib.crc32(str(m).encode()) % 2      # PROP-126・127 の半分 (molecule_id)
    fst = {}
    for a in ('d', 'dg', 'dA', 'dAg', 'bA', 'bAg'):
        fst[a] = dict(all=fstar_tab(a, None, hd))
    fst['dg']['read'] = fstar_tab('dg', (1,), hd); fst['dAg']['read'] = fstar_tab('dAg', (1,), hd)
    fst['bAg']['read_p127'] = fstar_tab('bAg', (1,), hm)
    log('f* 2 層 (J-c1np × C2b)', {a: (round(v['all']['two_layer|c1np|c2b']['pt'], 3), [round(x, 3) for x in v['all']['two_layer|c1np|c2b']['ci']]) for a, v in fst.items()},
        'β″_abs+守り 読む半分 (p127)', round(fst['bAg']['read_p127']['two_layer|c1np|c2b']['pt'], 4))

    # ---- (1) 4 群 (分子相当 = Σ_seed Δ / NS)
    MI = {l: S6.mol_info(FLd[l]) for l in SETS}

    def frame(per_a, per_b, keys):
        """keys = [(lane, m)]、per_* = (NS', n) の RR"""
        na, nb = per_a.shape[0], per_b.shape[0]
        ns = max(na, nb)
        A = np.broadcast_to(per_a, (ns, len(keys))) if na == 1 else per_a
        Bm = np.broadcast_to(per_b, (ns, len(keys))) if nb == 1 else per_b
        rows = []
        for i in range(ns):
            rows.append(pd.DataFrame(dict(molecule_id=[f'{l}:{m}' for l, m in keys], lane=[l for l, _ in keys], m=[m for _, m in keys],
                                          d1=A[i] - Bm[i], rr_b=Bm[i], rr_a=A[i], seed=i)))
        D = pd.concat(rows, ignore_index=True)
        D['g4'] = [MI[l].g4.get(m) for l, m in zip(D.lane, D.m)]
        assert D.g4.notna().all()
        return D, ns

    def four(D, ns):
        L = D[D.d1 < 0]; Gn = D[D.d1 > 0]
        o = dict(n_mol=int(D.molecule_id.nunique()), net=float(D.d1.sum() / ns), loss=float(L.d1.sum() / ns), gain=float(Gn.d1.sum() / ns),
                 top1_loss=float(L[L.rr_b == 1.0].d1.sum() / ns), groups={})
        for g in S6.G4:
            x = D[D.g4 == g]; lo = x[x.d1 < 0]
            o['groups'][g] = dict(n_mol=int(x.molecule_id.nunique()), net=float(x.d1.sum() / ns), loss=float(lo.d1.sum() / ns),
                                  gain=float(x[x.d1 > 0].d1.sum() / ns), top1_loss=float(lo[lo.rr_b == 1.0].d1.sum() / ns),
                                  n_loss_mol=int(lo.molecule_id.nunique()),
                                  loss_share=float(lo.d1.sum() / L.d1.sum()) if len(L) else None)
        assert abs(sum(v['net'] for v in o['groups'].values()) - o['net']) < 1e-9
        return o

    def per_of(a, keys):
        """腕の (NS', n) の RR。8 seed の腕は seed ごと、まとめた C と v5 は 1 行"""
        if a in ARMS_S:
            return seed_rr(ARMS_S[a], keys)
        if a == 'v5':
            return np.array([[B[(l, 'v5jp')][m] if l in Jm else base9[(l, m)] for l, m in keys]])
        pp, w = ARMS_A[a]
        return np.array([FT.rr([pp[(DN, w, l)][m] for l, m in keys])])
    KEYS = {'j_c1np': [('j_c1np', m) for m in Jm['j_c1np']], 'j_c1x': [('j_c1x', m) for m in Jm['j_c1x']]}
    for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
        s = S1[PS.cell_mask(S1, cc)]
        KEYS[{'C1': 'MM2-A_C1'}.get(cc, cc)] = list(zip(s.lane, s.molecule_id))
    FOURP = {'b-v5': ('b', 'v5'), 'd-v5': ('d', 'v5'), 'dg-v5': ('dg', 'v5'), 'd-b': ('d', 'b'),
             'dAg-v5': ('dAg', 'v5'), 'bAg-v5': ('bAg', 'v5'), 'dAg-bAg': ('dAg', 'bAg')}
    fourres = {}
    for pk, (a, b) in FOURP.items():
        fourres[pk] = {}
        for cell, keys in KEYS.items():
            D, ns = frame(per_of(a, keys), per_of(b, keys), keys)
            fourres[pk][cell] = four(D, ns)
    h3 = dict(b_v5_jc1np_net=[fourres['b-v5']['j_c1np']['net'], -27.52672676250534],
              b_v5_jc1np_both_net=[fourres['b-v5']['j_c1np']['groups']['both']['net'], -11.094993201243202])
    h3['pass_'] = bool(all(abs(x - y) < 1e-6 for x, y in h3.values()))
    log('4 群 検算 (p126-s0 の β″_abs − v5 の J-c1np)', h3)
    assert h3['pass_'], h3

    # ---- (3) P10: 救う対象
    tgt = {}
    for l in C2B:
        F = pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'), columns=['molecule_id', 'y', 'e1_raw'])
        F['molecule_id'] = F.molecule_id.astype(str)
        T_ = F[F.y].assign(h=np.isfinite(F.e1_raw[F.y].values.astype(float)))
        te = T_.groupby('molecule_id').h.any()
        tgt.update({(l, m): True for m in te.index[~te.values]})
    n_tgt = len(tgt)
    s = S1[PS.cell_mask(S1, 'C2b')].copy()
    s['tgt'] = [(l, m) in tgt for l, m in zip(s.lane, s.molecule_id)]
    p10 = dict(n_target_all_c2b_lanes=n_tgt, n_target_in_cell=int(s.tgt.sum()), n_cell=int(len(s)))
    for pk, (a, b) in (('d-b', ('d', 'b')), ('dA-bA', ('dA', 'bA')), ('dg-b', ('dg', 'b')), ('dAg-bAg', ('dAg', 'bAg'))):
        o = {}
        for nm, mk in (('target', s.tgt.values), ('non_target', ~s.tgt.values)):
            x = s[mk]; d = (x[a] - x[b]).values
            bb = R1.Boot(x.cl.values.astype(str), BSEED).mean(d)
            o[nm] = dict(n=int(len(x)), d=float(d.mean()), ci=R1.ci(bb), rr_a=float(x[a].mean()), rr_b=float(x[b].mean()),
                         touched=int((d != 0).sum()), contrib_to_c2b=float(d.sum() / len(s)))
        p10[pk] = o
    log('P10', n_tgt, {k: (round(v['target']['d'], 4), round(v['non_target']['d'], 4)) for k, v in p10.items() if isinstance(v, dict)})
    assert n_tgt == 496, ('救う対象の数が p128-g0 (496) と違う', n_tgt)

    # ---- (5) jnp_c1 の内訳 (δ − β″_abs)
    mids = sorted(FLd['jnp_c1'].molecule_id.unique())
    kj = [('jnp_c1', m) for m in mids]
    rb = np.array([[rk[('b2_abs', sd)].get(k, 0) for k in kj] for sd in SEEDS])
    rd = np.array([[rk[('delta', sd)].get(k, 0) for k in kj] for sd in SEEDS])
    rg = np.array([[GP[(isel, sd, 'jnp_c1')][m] for m in mids] for sd in SEEDS])
    RB, RD, RG = FT.rr(rb), FT.rr(rd), FT.rr(rg)
    dd = RD - RB; n = len(mids)
    cat = np.where((rb == 1) & (rd != 1), 'lost_top1', np.where((rb != 1) & (rd == 1), 'gained_top1',
                   np.where(rb == rd, 'same', np.where(RD < RB, 'down_other', 'up_other'))))
    dec = {}
    for cname in ('lost_top1', 'gained_top1', 'down_other', 'up_other', 'same'):
        mk = cat == cname
        dec[cname] = dict(cases_per_seed=float(mk.sum() / NS), contrib=float(dd[mk].sum() / (NS * n)),
                          per_case=float(dd[mk].mean()) if mk.any() else None,
                          guard_contrib=float((RG - RD)[mk].sum() / (NS * n)), n_mol_any_seed=int(mk.any(0).sum()))
    assert abs(sum(v['contrib'] for v in dec.values()) - s1['vs']['delta-b2_abs']['jnp_c1']['d']) < 1e-9
    L1 = cat == 'lost_top1'
    bins = [(2, 2), (3, 3), (4, 5), (6, 10), (11, 25), (0, 0)]
    rdist = {f'{lo}-{hi}' if lo else 'out25': float(((rd[L1] >= lo) & (rd[L1] <= hi)).sum() / NS) if lo else float((rd[L1] == 0).sum() / NS)
             for lo, hi in bins}
    g_after = dict(back_to_1=float((rg[L1] == 1).sum() / NS), guard_rr_mean=float(RG[L1].mean()), delta_rr_mean=float(RD[L1].mean()))
    g4l = pd.Series([MI['jnp_c1'].g4[m] for m in np.array(mids)[np.where(L1)[1]]]).value_counts().div(NS).to_dict()
    # 分子単位 (8 seed の平均の RR): β″_abs が 1 位 (全 seed) で δ が下がった分子
    mb1 = (rb == 1).all(0); md1 = (RD.mean(0) < 1)
    mol = dict(n_b2_top1_all_seeds=int(mb1.sum()), n_of_those_delta_below=int((mb1 & md1).sum()),
               contrib_of_those=float(dd.mean(0)[mb1 & md1].sum() / n),
               per_mol_of_those=float(dd.mean(0)[mb1 & md1].mean()) if (mb1 & md1).any() else None,
               delta_rr_of_those=float(RD.mean(0)[mb1 & md1].mean()) if (mb1 & md1).any() else None)
    # まとめた C の 1 位を失った分子の δ の 1 位の候補の旗 (winner_flag = e1・lib・pc・A・fz の最初)
    Rt_d = tabd['jnp_c1'][0]
    top = Rt_d[Rt_d.pos == 1].set_index('m')
    pb = np.array([posb[(DN, 'c', 'jnp_c1')][m] for m in mids]); pd_ = np.array([posd[(DN, 'c', 'jnp_c1')][m] for m in mids])
    pg = np.array([posd[(DN, 'g', 'jnp_c1')][m] for m in mids])
    lostA = (pb == 1) & (pd_ != 1)
    win = pd.Series([S4.winner_flag(FLd['jnp_c1'], int(top.i[m]))[0] for m in np.array(mids)[lostA]]).value_counts().to_dict()
    e1win = int(sum(bool(FLd['jnp_c1'].e1_rank.values[int(top.i[m])] == 1) for m in np.array(mids)[lostA]))
    aggd = dict(n_lost_top1=int(lostA.sum()), n_gained_top1=int(((pb != 1) & (pd_ == 1)).sum()),
                contrib_lost=float((FT.rr(pd_) - FT.rr(pb))[lostA].sum() / n), d_all=float((FT.rr(pd_) - FT.rr(pb)).mean()),
                delta_rank_of_lost={str(k): int(v) for k, v in pd.Series(np.where(pd_[lostA] == 0, 99, pd_[lostA])).value_counts().sort_index().items()},
                delta_winner_flag_of_lost=win, delta_winner_is_e1top=e1win,
                guard_back_to_1=int((pg[lostA] == 1).sum()), guard_contrib_lost=float((FT.rr(pg) - FT.rr(pd_))[lostA].sum() / n),
                guard_d_all=float((FT.rr(pg) - FT.rr(pd_)).mean()), g4_of_lost=pd.Series([MI['jnp_c1'].g4[m] for m in np.array(mids)[lostA]]).value_counts().to_dict())
    jnp = dict(n_mol=n, d_total=float(dd.mean()), by_case=dec, lost_top1_delta_rank_per_seed=rdist, lost_top1_guard=g_after,
               lost_top1_g4_per_seed=g4l, mol_level=mol, aggregated=aggd)
    log('jnp_c1', {k: (round(v['cases_per_seed'], 1), round(v['contrib'], 4)) for k, v in dec.items()}, 'agg', {k: aggd[k] for k in ('n_lost_top1', 'n_gained_top1', 'guard_back_to_1')})

    res = dict(prop='PROP-128', stage='p128-s1b', note='記述 (行・判定・θ は p128-rule・p128-s1 のまま)。まとめた C = 8 seed の確率の平均で並べ raw の平均で守りの差 (提出と同じ、SMILES の無い行を除く)',
               theta=dict(delta=th_d, b2_abs=TH_B), identity=dict(seed_ranks='δ・β″_abs の 8 seed の順位が保存の ranks と全 lane 全分子一致 (assert)',
                                                                  p127_c0=p127chk, s1_contrast='8 seed の d − b が s1 の D3・jnp_c1 と 1e-9 で一致', four_h3=h3),
               fire_frac=fire, compare=cmp_, fstar=fst, four=fourres, p10=p10, jnp_c1=jnp)
    json.dump(res, open(os.path.join(EV, 's1b.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    S1[['lane', 'molecule_id', 'panel', 'layer', 'cl', 'base'] + list(ARMS_S) + list(ARMS_A)].to_parquet(os.path.join(OUT, 'per_mol9.parquet'))
    log('s1b.json を書いた')


if __name__ == '__main__':
    main()
