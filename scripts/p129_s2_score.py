"""PROP-129 段 4 の採点 (p129-s2、.venv、CPU)。p129_s2.py --stage score から呼ぶ。式は experiments/evidence/p129-rule2/rules.json
(D の点を見る前に凍結) の score・verdict・contrasts・guard・lb のとおり (新しく選ばない)。

  4 マス: A = δ (p129/pred/delta、段 2) / B = 束 (p129/pred/deltaLR、段 2) / C = δ_J (p130/pred/ranks.pkl の rk、学び直さない) /
          D = 束_J (p129/s2/pred/deltaLR_J)。記述: Ca = δ_Ja (rk) / Da = 束_Ja (p129/s2/pred/deltaLR_Ja)
  identity: A・B の 9 lane の RR の 8 seed 平均 = p129/s1_per_mol.parquet、C・Ca = p130/pred/s1_per_mol.parquet、
            届かない分子は守りなしの 6 腕で RR 0、C+守りの θ = 130 の q50 1.88996 (gridJ[2])、A+守り = p128 の GP (θ 1.954)
  主: D − C の D3 (9 lane・8 seed・層ごとの塊の paired bootstrap + τ)、行 (点 ≥ +0.004 かつ下端 > 0 / 上端 < 0 / 他)
  出力: experiments/evidence/p129-s2/s2.json (上書きしない)・data/processed/p129/s2/s2_per_mol.parquet (git 外)
"""
import json, os, pickle, zlib

import numpy as np
import pandas as pd

import p129_s2 as S
import p129_fit as FT
import p129_k as K
from c129 import R_MAIN

PR = S.PR
P130 = S.P130
LANES9, SEEDS8 = S.LANES9, S.SEEDS8
JM_ALL = ['j_c1np', 'j_c1x', 'j_np', 'tims300']
JM_AB = ['j_c1np', 'j_c1x']                    # A・B (段 2) が予測した J
THETA_C = 1.8899601718792158
NSPEC_EDGES = (2.40, 3.5)


def log(*a):
    print('[p129 s2 score]', *a, flush=True)


def rr(pos):
    return FT.rr(pos)


def boot_mol(d, seed):
    return FT.boot_mol(d, seed=seed)


def stage_score():
    import p119_score as PS
    from c127.guard import ranked_table, guard
    R = json.load(open(os.path.join(S.EVR, 'rules.json')))
    out_p = os.path.join(S.EVS, 's2.json')
    assert not os.path.exists(out_p), 's2.json は書き済み (上書きしない)'
    assert os.path.exists(os.path.join(S.S2, 'run_done.txt')), 'run を先に'
    FL = S.load_eval()
    for t, F in FL.items():
        F['k'] = F.mkey.fillna('#' + F.key)
        F['y'] = F.y.astype(bool)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'panel', 'layer', 'cl', 'base'])
    S1['molecule_id'] = S1.molecule_id.astype(str)
    key9 = list(zip(S1.lane, S1.molecule_id))
    JM = {t: sorted(FL[t].molecule_id.unique()) for t in JM_ALL}
    W = PS.W
    res = dict(prop='PROP-129', id='p129-s2', stage='段 4 の採点 (D − C ほか、rules2.json のとおり)', identity={})

    # ---------------------------------------------------------------- 順位 (seed ごと)
    POS = {}                                        # cell -> [ {(t, m): pos} × 8 ]
    RAW = {}
    for c, (d, a) in {'A': (os.path.join(PR, 'p129', 'pred'), 'delta'), 'B': (os.path.join(PR, 'p129', 'pred'), 'deltaLR'),
                      'D': (S.PRED, 'deltaLR_J'), 'Da': (S.PRED, 'deltaLR_Ja')}.items():
        obj = 'binary' if a == 'delta' else 'lambdarank'
        L_ = [pickle.load(open(os.path.join(d, f'{a}_s{sd}.pkl'), 'rb')) for sd in SEEDS8]
        tabs = [t for t in FL if t in L_[0]['P']]
        RAW[c] = {t: np.stack([x['P'][t] for x in L_]) for t in tabs}
        if c in ('D', 'Da'):
            RAW[c + '_gain'] = [x['gain'] for x in L_]
        POS[c] = []
        for i in range(8):
            dd = {}
            for t in tabs:
                F = FL[t]
                s, _ = FT.seed_scores(obj, F.molecule_id.values, RAW[c][t][i])
                dd.update({(t, m): int(v) for m, v in FT.ranks_pos(F.molecule_id.values, s, F.A_a_rank.values, F.k.values, F.y.values).items()})
            POS[c].append(dd)
    RK = pickle.load(open(os.path.join(P130, 'pred', 'ranks.pkl'), 'rb'))
    assert RK['seeds'] == SEEDS8
    for c, a in (('C', 'delta_J'), ('Ca', 'delta_Ja')):
        POS[c] = [{k_: int(v) for k_, v in RK['rk'][(a, sd)].items()} for sd in SEEDS8]
    PER = {c: np.array([rr([POS[c][i].get(k_, 0) for k_ in key9]) for i in range(8)]) for c in POS}
    jt = {c: (JM_AB if c in ('A', 'B') else JM_ALL) for c in POS}
    PERJ = {c: {t: np.array([rr([POS[c][i].get((t, m), 0) for m in JM[t]]) for i in range(8)]) for t in jt[c]} for c in POS}
    # identity: A・B = 段 2、C・Ca = 130
    P9 = pd.read_parquet(os.path.join(PR, 'p129', 's1_per_mol.parquet')); P9['molecule_id'] = P9.molecule_id.astype(str)
    P0 = pd.read_parquet(os.path.join(P130, 'pred', 's1_per_mol.parquet')); P0['molecule_id'] = P0.molecule_id.astype(str)
    for c, (ref, col) in {'A': (P9, 'delta'), 'B': (P9, 'deltaLR'), 'C': (P0, 'delta_J'), 'Ca': (P0, 'delta_Ja')}.items():
        r_ = ref.set_index(['lane', 'molecule_id'])[col].reindex(pd.MultiIndex.from_tuples(key9)).values
        assert not np.isnan(r_).any(), (c, '分子の欠け')
        res['identity'][f'{c}_vs_saved'] = float(np.abs(PER[c].mean(0) - r_).max())
        assert res['identity'][f'{c}_vs_saved'] < 1e-12, (c, res['identity'])
    for t in JM:
        assert JM[t] == RK['mids'][t], (t, '分子の並びが ranks.pkl と違う')
    tin = {(t, m) for t in LANES9 for m in set(FL[t].molecule_id[FL[t].y])}
    S1['reach'] = [k_ in tin for k_ in key9]
    reachJ = {t: np.array([m in set(FL[t].molecule_id[FL[t].y]) for m in JM[t]]) for t in JM}
    for c in POS:
        assert (PER[c][:, ~S1.reach.values] == 0).all(), (c, '届かない分子に RR')
        for t in PERJ[c]:
            assert (PERJ[c][t][:, ~reachJ[t]] == 0).all(), (c, t)
    res['identity']['unreached_rr0'] = True
    for c in POS:
        S1[c] = PER[c].mean(0)

    # ---------------------------------------------------------------- 対の器
    def cellpt(v, c, X=None):
        X = S1 if X is None else X
        mk = PS.cell_mask(X, c).values
        return float(np.asarray(v)[mk].mean()) if mk.any() else 0.0

    def pair9(pa, pb, mask=None):
        """9 lane の D3 (塊の paired bootstrap + τ)。mask: 9 lane の分子の部分 (J の兄弟なし等)"""
        X = S1 if mask is None else S1[mask].copy()
        pa_ = pa if mask is None else pa[:, mask]
        pb_ = pb if mask is None else pb[:, mask]
        X = X.copy(); X['_a'] = pa_.mean(0); X['_b'] = pb_.mean(0)
        c = PS.contrast(X, '_a', '_b')
        dseed = pa_ - pb_
        ps = np.array([sum(W[cc] * cellpt(dseed[i], cc, X) for cc in W) for i in range(8)])
        tau = float(ps.std(ddof=1) / np.sqrt(8))
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        o = dict(D3=dict(d=c['D3']['d'], se=c['D3']['s'], tau=tau, s=s, lo=c['D3']['d'] - 1.96 * s, hi=c['D3']['d'] + 1.96 * s),
                 mb32_loo=c['mb32_loo'], D3_x2a=float(W['C1'] * c['C1']['d'] + W['C2b'] * c['C2b']['d']), cells={})
        for cc in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1'):
            pc = np.array([cellpt(dseed[i], cc, X) for i in range(8)]); t_ = float(pc.std(ddof=1) / np.sqrt(8))
            s_ = float(np.sqrt(c[cc]['se'] ** 2 + t_ ** 2))
            o['cells'][cc] = dict(n=c[cc]['n'], d=c[cc]['d'], se=c[cc]['se'], tau=t_, s=s_, lo=c[cc]['d'] - 1.96 * s_, hi=c[cc]['d'] + 1.96 * s_,
                                  touched=c[cc].get('touched'))
        D = o['D3']
        o['row'] = 1 if (D['d'] >= 0.004 and D['lo'] > 0) else (3 if D['hi'] < 0 else 2)
        o['verdict'] = {1: 'positive (local)', 2: 'tie (local)', 3: 'rejected (local)'}[o['row']]
        return o, c, X

    def jone(pa, pb, seed):
        d = pa.mean(0) - pb.mean(0)
        b = boot_mol(d, seed)
        tau = float((pa - pb).mean(1).std(ddof=1) / np.sqrt(len(pa)))
        se = float(b.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
        return dict(n=int(len(d)), d=float(d.mean()), se=se, tau=tau, s=s, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s),
                    moved=int((np.abs(d) > 1e-12).sum())), b

    def full(ca, cb, pa=None, pb=None, ja=None, jb=None, mask=None):
        pa = PER[ca] if pa is None else pa; pb = PER[cb] if pb is None else pb
        ja = PERJ[ca] if ja is None else ja; jb = PERJ[cb] if jb is None else jb
        o, c, X = pair9(pa, pb, mask)
        o['J'] = {}; reps = {}
        for t in JM:
            if t in ja and t in jb:
                o['J'][t], reps[t] = jone(ja[t], jb[t], 20261103 + JM_ALL.index(t))
        if 'j_c1np' in reps and mask is None:
            # D3_tt′ = 0.2·J-c1np + 0.3·G_C2a + 0.3·G_C2b (J-c1x は C・D で学習内なので入れない、rules2 score.D3_tt_prime)
            X['_d'] = pa.mean(0) - pb.mean(0)
            bc = {cc: PS.boot_cell(X, cc, '_d')[0] for cc in ('C2a', 'C2b')}
            pt = 0.2 * o['J']['j_c1np']['d'] + 0.3 * c['C2a']['d'] + 0.3 * c['C2b']['d']
            bt = 0.2 * reps['j_c1np'] + 0.3 * bc['C2a'] + 0.3 * bc['C2b']
            dseed = pa - pb
            ps = np.array([0.2 * (ja['j_c1np'][i] - jb['j_c1np'][i]).mean() + 0.3 * cellpt(dseed[i], 'C2a') + 0.3 * cellpt(dseed[i], 'C2b') for i in range(8)])
            tau = float(ps.std(ddof=1) / np.sqrt(8)); se = float(bt.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
            o['D3_tt_prime'] = dict(d=float(pt), se=se, tau=tau, s=s, lo=float(pt - 1.96 * s), hi=float(pt + 1.96 * s))
        return o

    def short(o):
        r = dict(D3={k: round(v, 5) for k, v in o['D3'].items()}, row=o['row'],
                 cells={k: dict(d=round(v['d'], 4), lo=round(v['lo'], 4), hi=round(v['hi'], 4)) for k, v in o['cells'].items()})
        if 'D3_tt_prime' in o:
            r['D3_tt_prime'] = {k: round(v, 5) for k, v in o['D3_tt_prime'].items()}
        return r

    # ---------------------------------------------------------------- 主・交互作用・D − B・D − A・J の段
    res['contrasts'] = {}
    for nm, (a, b) in {'D-C': ('D', 'C'), 'B-A': ('B', 'A'), 'C-A': ('C', 'A'), 'D-B': ('D', 'B'), 'D-A': ('D', 'A'),
                       'Da-Ca': ('Da', 'Ca'), 'D-Da': ('D', 'Da'), 'C-Ca': ('C', 'Ca')}.items():
        res['contrasts'][nm] = full(a, b)
        log(nm, json.dumps(short(res['contrasts'][nm])['D3']))
    chk = res['contrasts']['B-A']['D3']['d']
    s1 = json.load(open(os.path.join(ROOT_EV(), 'p129-s1', 's1.json')))
    res['identity']['B-A_vs_s1'] = float(abs(chk - s1['contrasts']['deltaLR-delta']['D3']['d']))
    assert res['identity']['B-A_vs_s1'] < 1e-12, res['identity']
    I_pa = PER['D'] - PER['C'] - PER['B'] + PER['A']
    I_ja = {t: PERJ['D'][t] - PERJ['C'][t] - PERJ['B'][t] + PERJ['A'][t] for t in JM_AB}
    res['contrasts']['I'] = full(None, None, pa=I_pa, pb=0 * I_pa, ja=I_ja, jb={t: 0 * v for t, v in I_ja.items()})
    lj = pd.read_parquet(os.path.join(P130, 'q', 'lane_jsib.parquet')); lj['molecule_id'] = lj.molecule_id.astype(str)
    sib = dict(zip(zip(lj.lane, lj.molecule_id), lj.jsib07.astype(bool)))
    assert len(sib) == len(S1)
    nosib = ~np.array([sib[k_] for k_ in key9])
    S1['jsib07'] = ~nosib
    res['jsib_counts'] = S1.groupby('lane').jsib07.sum().astype(int).to_dict()
    for nm, (a, b) in {'D-B_nosib': ('D', 'B'), 'D-A_nosib': ('D', 'A'), 'D-C_nosib': ('D', 'C'), 'B-A_nosib': ('B', 'A')}.items():
        o, _, _ = pair9(PER[a], PER[b], mask=nosib)
        res['contrasts'][nm] = o
    main = res['contrasts']['D-C']
    res['main'] = dict(pair='D (束_J) − C (δ_J)', row=main['row'], verdict=main['verdict'], D3=main['D3'], D3_x2a=main['D3_x2a'],
                       mb32_loo=main['mb32_loo'], loo_lo_pos=bool(main['mb32_loo']['min'] - 1.96 * main['D3']['s'] > 0),
                       next_candidate=bool(main['D3']['lo'] > 0),
                       selection_note=R['verdict']['selection_note'])
    Iv = res['contrasts']['I']['D3']
    res['interaction_reading'] = ('少ないデータがモデルの改善を縛っていた見込み' if Iv['lo'] > 0 else
                                  ('区別できない' if Iv['lo'] <= 0 <= Iv['hi'] else '上端 < 0 (J を足すと束の効きが減る側)'))
    log('main D − C', json.dumps({k: round(v, 4) for k, v in main['D3'].items()}), main['verdict'], '| I', json.dumps({k: round(v, 4) for k, v in Iv.items()}))

    # ---------------------------------------------------------------- 層ごとの MRR と C の届く分子の MRR
    lay = {}
    for c in POS:
        lay[c] = {}
        for cc in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1'):
            mk = PS.cell_mask(S1, cc).values
            lay[c][cc] = dict(n=int(mk.sum()), n_reach=int((mk & S1.reach.values).sum()), mrr=float(S1.loc[mk, c].mean()),
                              mrr_reach=float(S1.loc[mk & S1.reach.values, c].mean()))
        for t in PERJ[c]:
            lay[c][t] = dict(n=len(JM[t]), n_reach=int(reachJ[t].sum()), mrr=float(PERJ[c][t].mean()), mrr_reach=float(PERJ[c][t][:, reachJ[t]].mean()))
        lay[c]['by_lane_reach'] = {ln: float(S1.loc[(S1.lane == ln) & S1.reach, c].mean()) for ln in LANES9}
    res['layers'] = lay

    # ---------------------------------------------------------------- H の OOF (jsib07 False の H の学習の問い)
    AL = S.load_tab()
    TJ = AL[AL.sel_J].reset_index(drop=True)
    O = pickle.load(open(os.path.join(P130, 'fit', 'oof.pkl'), 'rb'))
    selJ = np.asarray(O['sel']['delta_J'], bool)
    isH = TJ.set.isin(['h', 'h_c1']).values
    TH = TJ[isH].reset_index(drop=True)
    assert TH.qid.nunique() == 1143
    X, base, o8 = K.h_table()
    TA = X[base].reset_index(drop=True)
    assert set(TA.qid) == set(TH.qid)
    sibq = TH.groupby('qid', sort=False).jsib07.first().astype(bool)
    assert int(sibq.sum()) == 128, int(sibq.sum())

    def h_rr(T, scores):
        M = K.MRR25(T)
        return pd.Series(M.rr(scores), index=M.qids)
    H = {}
    for c in ('A', 'B', 'C', 'D'):
        per = []
        for i, sd in enumerate(SEEDS8):
            if c == 'A':
                T_, raw, obj = TA, o8['oof']['delta'][sd][1][base], 'binary'
            elif c == 'B':
                T_, raw, obj = TA, pickle.load(open(os.path.join(PR, 'p129', 'oof', f'deltaLR_s{sd}.pkl'), 'rb'))['oof'], 'lambdarank'
            elif c == 'C':
                T_, raw, obj = TH, O['oof'][sd][1][selJ][isH], 'binary'
            else:
                T_, raw, obj = TH, pickle.load(open(os.path.join(S.OOFD, f'deltaLR_J_s{sd}.pkl'), 'rb'))['oof'][isH], 'lambdarank'
            assert len(raw) == len(T_)
            s_, _ = FT.seed_scores(obj, T_.qid.values, raw)
            per.append(h_rr(T_, s_).reindex(sibq.index).values)
        H[c] = np.array(per)
    qly = TH.groupby('qid', sort=False).layer.first().reindex(sibq.index).values
    keep = ~sibq.values

    def hpair(pa, pb, seed=20261106):
        o_ = {}
        d = (pa - pb)
        for l in ('C1', 'C2a', 'C2b'):
            mk = keep & (qly == l)
            dm = d[:, mk].mean(0)
            b = boot_mol(dm, seed + ('C1', 'C2a', 'C2b').index(l))
            tau = float(d[:, mk].mean(1).std(ddof=1) / np.sqrt(8)); s = float(np.sqrt(b.std() ** 2 + tau ** 2))
            o_[l] = dict(n=int(mk.sum()), d=float(dm.mean()), s=s, lo=float(dm.mean() - 1.96 * s), hi=float(dm.mean() + 1.96 * s), _b=b,
                         _ps=d[:, mk].mean(1))
        pt = 0.2 * o_['C1']['d'] + 0.3 * o_['C2a']['d'] + 0.3 * o_['C2b']['d']
        bt = 0.2 * o_['C1']['_b'] + 0.3 * o_['C2a']['_b'] + 0.3 * o_['C2b']['_b']
        ps = 0.2 * o_['C1']['_ps'] + 0.3 * o_['C2a']['_ps'] + 0.3 * o_['C2b']['_ps']
        tau = float(ps.std(ddof=1) / np.sqrt(8)); s = float(np.sqrt(bt.std() ** 2 + tau ** 2))
        for l in ('C1', 'C2a', 'C2b'):
            o_[l].pop('_b'); o_[l].pop('_ps')
        o_['D3_H'] = dict(d=float(pt), s=s, lo=float(pt - 1.96 * s), hi=float(pt + 1.96 * s))
        return o_
    res['H_oof'] = dict(n_q_read=int(keep.sum()), n_jsib07=int(sibq.sum()),
                        mrr={c: {l: float(H[c][:, keep & (qly == l)].mean()) for l in ('C1', 'C2a', 'C2b')} for c in H},
                        pairs={nm: hpair(H[a], H[b]) for nm, (a, b) in {'D-C': ('D', 'C'), 'B-A': ('B', 'A'), 'C-A': ('C', 'A'), 'D-B': ('D', 'B')}.items()},
                        note='D・C は H ∪ J の OOF (D = s2/oof、C = p130/fit/oof.pkl)、B・A は H だけの OOF (p129/oof・p128/fit/oof.pkl)。H の割りは 4 マスで同じ')
    Ip = H['D'] - H['C'] - H['B'] + H['A']
    res['H_oof']['pairs']['I'] = hpair(Ip, 0 * Ip)
    log('H OOF D − C', json.dumps(res['H_oof']['pairs']['D-C']['D3_H']))

    # ---------------------------------------------------------------- I_dev (tims300 ↔ MM2-A、正解の metric key で結ぶ)
    T3 = FL['tims300']
    sl = T3.drop_duplicates('molecule_id').set_index('molecule_id').src_lane
    m3 = JM['tims300']
    k3 = T3[T3.y].groupby('molecule_id').k.min()
    nk = 0
    for m in m3:
        Fm = FL[sl[m]]
        km = Fm[Fm.y & (Fm.molecule_id == m)].k.min() if m in set(Fm.molecule_id) else None
        if m in k3.index and km is not None and not (isinstance(km, float) and np.isnan(km)):
            assert k3[m] == km, (m, '正解の metric key が tims300 と MM2-A で違う')
            nk += 1
    res['identity']['I_dev_key_match'] = nk
    idev = {}
    for a, b in (('D', 'C'), ('Da', 'Ca'), ('C', 'Ca')):
        dt = np.array([rr([POS[a][i].get(('tims300', m), 0) for m in m3]) - rr([POS[b][i].get(('tims300', m), 0) for m in m3]) for i in range(8)])
        dm = np.array([rr([POS[a][i].get((sl[m], m), 0) for m in m3]) - rr([POS[b][i].get((sl[m], m), 0) for m in m3]) for i in range(8)])
        z = np.zeros_like(dt)
        idev[f'{a}-{b}'] = dict(tims=jone(dt, z, 20261107)[0], mm2a300=jone(dm, z, 20261108)[0], I_dev=jone(dt - dm, z, 20261109)[0])
    res['I_dev'] = idev

    # ---------------------------------------------------------------- lib_nspec の幅 (記述)
    def nspec_bin(F):
        t = F[F.y].groupby('molecule_id')['e1__lib_nspec'].first()
        out = {}
        for m in F.molecule_id.unique():
            if m not in t.index:
                out[m] = 'unreached'
            elif pd.isna(t[m]):
                out[m] = 'missing'
            else:
                v = float(t[m]); out[m] = 'le2.40' if v <= NSPEC_EDGES[0] else ('2.40-3.5' if v <= NSPEC_EDGES[1] else 'gt3.5')
        return out
    nb9 = {}
    for t in LANES9:
        nb9.update({(t, m): b for m, b in nspec_bin(FL[t]).items()})
    S1['nspec'] = [nb9[k_] for k_ in key9]
    nbJ = nspec_bin(FL['j_c1np'])
    ns_res = {}
    grp = {'C1_mm2a': PS.cell_mask(S1, 'C1').values, 'jnp_c1': PS.cell_mask(S1, 'jnp_c1').values,
           'C2a': PS.cell_mask(S1, 'C2a').values, 'C2b': PS.cell_mask(S1, 'C2b').values}
    for nm, (a, b) in {'D-C': ('D', 'C'), 'B-A': ('B', 'A'), 'D-B': ('D', 'B')}.items():
        ns_res[nm] = {}
        d9 = PER[a].mean(0) - PER[b].mean(0)
        dJ = PERJ[a]['j_c1np'].mean(0) - PERJ[b]['j_c1np'].mean(0)
        binsJ = np.array([nbJ[m] for m in JM['j_c1np']])
        for g, mk in list(grp.items()) + [('j_c1np', None)]:
            ns_res[nm][g] = {}
            for bn in ('le2.40', '2.40-3.5', 'gt3.5', 'missing', 'unreached'):
                if mk is None:
                    v = dJ[binsJ == bn]
                else:
                    v = d9[mk & (S1.nspec.values == bn)]
                if not len(v):
                    continue
                bb = boot_mol(v, 20261110)
                ns_res[nm][g][bn] = dict(n=int(len(v)), d=float(v.mean()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)),
                                         sum_mol=float(v.sum()))
    res['lib_nspec'] = ns_res

    # ---------------------------------------------------------------- まとめた C の遷移 M9 (C → D)
    def cat(p):
        return np.select([p == 1, p == 2, p == 3, (p >= 4) & (p <= 25)], ['1', '2', '3', '4-25'], 'out')
    AGG = {}
    for c in ('D', 'Da'):
        AGG[c] = {t: FT.agg_scores('lambdarank', FL[t].molecule_id.values, RAW[c][t]) for t in RAW[c]}
    FPD = {t: FT.ranks_pos(FL[t].molecule_id.values, AGG['D'][t][0], FL[t].A_a_rank.values, FL[t].k.values, FL[t].y.values) for t in AGG['D']}
    ENSC = RK['ENS']['delta_J']
    M9 = {}
    gl = dict(grp)
    for g, mk in list(gl.items()) + [(t, None) for t in ('j_c1np', 'j_c1x')]:
        if mk is None:
            ks = [(g, m) for m in JM[g]]
        else:
            ks = [k_ for k_, z in zip(key9, mk) if z]
        x0 = np.array([ENSC.get(k_, 0) for k_ in ks]); x1 = np.array([int(FPD[k_[0]].get(k_[1], 0)) for k_ in ks])
        x0 = np.where(x0 == 0, 999, x0); x1 = np.where(x1 == 0, 999, x1)
        y0 = rr(np.where(x0 <= 25, x0, 0)); y1 = rr(np.where(x1 <= 25, x1, 0))
        tab = pd.crosstab(pd.Series(cat(x0), name='C'), pd.Series(cat(x1), name='D'))
        drop = (x0 == 1) & (x1 > 1); fix = (x0 > 1) & (x1 == 1); sw23 = ((x0 == 2) & (x1 == 3)) | ((x0 == 3) & (x1 == 2))
        M9[g] = dict(n=int(len(x0)), table={f'{i}->{j}': int(tab.loc[i, j]) for i in tab.index for j in tab.columns if tab.loc[i, j]},
                     dropped_top=int(drop.sum()), dropped_rr=float((y1 - y0)[drop].sum()), fixed_top=int(fix.sum()), fixed_rr=float((y1 - y0)[fix].sum()),
                     swap23=int(sw23.sum()), swap23_rr=float((y1 - y0)[sw23].sum()), other_rr=float((y1 - y0)[~(drop | fix | sw23)].sum()),
                     total_rr=float((y1 - y0).sum()))
    res['M9_C_to_D'] = M9

    # ---------------------------------------------------------------- 守り (D は trees の格子・選ぶ半分、C は 130 の q50、A は p128 の θ 1.954)
    half = {}
    for t, F in FL.items():
        half.update({(t, m): h for m, h in _half_of(F).items()})          # p128_fit.half_of と同じ式 (正解の metric key の crc32 % 2)
    ch9 = np.array([half[k_] == 0 for k_ in key9])
    chJ = {t: np.array([half[(t, m)] == 0 for m in JM[t]]) for t in JM}
    gridD = R['arms']['deltaLR_J']['theta_grid']
    assert gridD == json.load(open(os.path.join(S.EVR, 'trees.json')))['arms']['deltaLR_J']['theta_grid']
    GPD = {ti: [dict() for _ in range(8)] for ti in range(len(gridD))}
    fire = {ti: np.zeros(8) for ti in range(len(gridD))}
    for i in range(8):
        for t, F in FL.items():
            s, r = FT.seed_scores('lambdarank', F.molecule_id.values, RAW['D'][t][i])
            Dt = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.k.values, e1top=(F.e1_rank == 1).values, y=F.y.values))
            Rt = ranked_table(Dt, drop_nosmiles=False)
            for ti, th in enumerate(gridD):
                G, info = guard(Rt, th)
                tp = G[G.y & (G.pos <= 25)].groupby('m').pos.min()
                GPD[ti][i].update({(t, m): int(v) for m, v in tp.items()})
                if t in LANES9:
                    fire[ti][i] += int(info.fire.sum())
    gD = {ti: (np.array([rr([GPD[ti][i].get(k_, 0) for k_ in key9]) for i in range(8)]),
               {t: np.array([rr([GPD[ti][i].get((t, m), 0) for m in JM[t]]) for i in range(8)]) for t in JM}) for ti in GPD}
    assert np.array_equal(gD[0][0], PER['D']) and all(np.array_equal(gD[0][1][t], PERJ['D'][t]) for t in JM), 'θ = 0 が D と違う'
    iC = RK['gridJ'].index(THETA_C) if THETA_C in RK['gridJ'] else None
    assert iC == 2, RK['gridJ']
    gC = (np.array([rr([RK['GP'][('delta_J', iC, sd, k_[0])].get(k_[1], 0) for k_ in key9]) for sd in SEEDS8]),
          {t: np.array([rr([RK['GP'][('delta_J', iC, sd, t)].get(m, 0) for m in JM[t]]) for sd in SEEDS8]) for t in JM})
    g0 = (np.array([rr([RK['GP'][('delta_J', 0, sd, k_[0])].get(k_[1], 0) for k_ in key9]) for sd in SEEDS8]))
    res['identity']['C_guard0_vs_C'] = float(np.abs(g0 - PER['C']).max())
    assert res['identity']['C_guard0_vs_C'] == 0.0
    P8 = pickle.load(open(os.path.join(PR, 'p128', 'pred', 'ranks.pkl'), 'rb'))
    assert abs(P8['grid'][2] - 1.9543314552835986) < 1e-15
    gA = (np.array([rr([P8['GP'][(2, sd, k_[0])].get(k_[1], 0) for k_ in key9]) for sd in SEEDS8]),
          {t: np.array([rr([P8['GP'][(2, sd, t)].get(m, 0) for m in JM[t]]) for sd in SEEDS8]) for t in JM_AB})

    def tt_half(pa, pb, ja, jb, sel9, selJ):
        v = pa.mean(0) - pb.mean(0)
        c2a = float(v[PS.cell_mask(S1, 'C2a').values & sel9].mean()); c2b = float(v[PS.cell_mask(S1, 'C2b').values & sel9].mean())
        c1 = float(v[PS.cell_mask(S1, 'C1').values & sel9].mean()); jn9 = float(v[PS.cell_mask(S1, 'jnp_c1').values & sel9].mean())
        jn = float((ja['j_c1np'].mean(0) - jb['j_c1np'].mean(0))[selJ['j_c1np']].mean())
        return dict(D3_tt_prime=0.2 * jn + 0.3 * c2a + 0.3 * c2b, D3=0.2 * c1 + 0.3 * c2a + 0.3 * c2b, C1=c1, jnp_c1=jn9, j_c1np=jn, C2a=c2a, C2b=c2b)
    curve = []
    for ti, th in enumerate(gridD):
        pa, ja = gD[ti]
        curve.append(dict(theta=th, choose=tt_half(pa, PER['D'], ja, PERJ['D'], ch9, chJ)['D3_tt_prime'],
                          read=tt_half(pa, PER['D'], ja, PERJ['D'], ~ch9, {t: ~v for t, v in chJ.items()})['D3_tt_prime'],
                          fire_frac=float(fire[ti].mean() / len(S1))))
    best = max(range(len(gridD)), key=lambda i: (round(curve[i]['choose'], 12), -i))
    pDg, jDg = gD[best]
    rdJ = {t: ~v for t, v in chJ.items()}
    gres = dict(grid=curve, sel_idx=int(best), theta_sel=gridD[best], theta_C=THETA_C, theta_A=float(P8['grid'][2]))
    gres['read_Dg_minus_Cg'] = tt_half(pDg, gC[0], jDg, gC[1], ~ch9, rdJ)
    gres['read_Dg_minus_Ag'] = tt_half(pDg, gA[0], jDg, gA[1], ~ch9, rdJ)
    gres['read_Cg_minus_C'] = tt_half(gC[0], PER['C'], gC[1], PERJ['C'], ~ch9, rdJ)
    gres['read_Dg_minus_D'] = tt_half(pDg, PER['D'], jDg, PERJ['D'], ~ch9, rdJ)
    gres['full_Dg_minus_Cg'] = full(None, None, pa=pDg, pb=gC[0], ja=jDg, jb=gC[1])
    gres['full_Dg_minus_Ag'] = full(None, None, pa=pDg, pb=gA[0], ja={t: jDg[t] for t in JM_AB}, jb=gA[1])
    res['guard'] = gres
    log('guard θ_sel', gridD[best], '| read D+g − C+g', json.dumps({k: round(v, 4) for k, v in gres['read_Dg_minus_Cg'].items()}))

    # ---------------------------------------------------------------- LB の第 1 段 (4) と帯の中心 [仮] (NB は作らない)
    stop_C = bool(gres['full_Dg_minus_Cg']['D3']['hi'] < 0)
    stop_A = bool(gres['full_Dg_minus_Ag']['D3']['hi'] < 0)
    rho = 0.35
    ctrC = gres['read_Dg_minus_Cg']['D3_tt_prime']; ctrA = gres['read_Dg_minus_Ag']['D3_tt_prime']
    res['lb'] = dict(rule=R['lb']['rule'], stop4_vs_Cg=stop_C, stop4_vs_Ag=stop_A,
                     D3_full_vs_Cg=gres['full_Dg_minus_Cg']['D3'], D3_full_vs_Ag=gres['full_Dg_minus_Ag']['D3'],
                     center_vs_Cg=dict(raw=ctrC, rho=rho * ctrC, rho_range=[0.1 * ctrC, 0.6 * ctrC]),
                     center_vs_Ag=dict(raw=ctrA, rho=rho * ctrA, rho_range=[0.1 * ctrA, 0.6 * ctrA], lb_partner=0.372),
                     note='相手の LB: 130 の δ_J+守り の LB の値は未着 (submission-p130-lb なし、11-06) → 帯は相手の値が出てから。幅 (SE・τ) は NB の段で p129_band の型で作る')
    res['lb']['stage1'] = 'stop(4)' if stop_C else 'go'

    # ---------------------------------------------------------------- 記述: lambdarank の有効な問い・gain の割合
    TJa = AL[AL.sel_Ja]
    for nm, T_ in (('deltaLR_J', TJ), ('deltaLR_Ja', TJa)):
        g = T_.groupby('qid').agg(ny=('y', 'sum'), n=('y', 'size'), layer=('layer', 'first'), src=('set', 'first'))
        v = (g.ny > 0) & (g.ny < g.n)
        res.setdefault('lambdarank_valid_q', {})[nm] = dict(by_layer=g[v].layer.value_counts().to_dict(), by_src=g[v].src.value_counts().to_dict(),
                                                           n_valid=int(v.sum()), n_q=int(len(g)))
    for c in ('D', 'Da'):
        sh = []
        for gg in RAW[c + '_gain']:
            gs = pd.Series(gg); tot = gs.sum()
            sh.append(dict(relx_vote=float(gs.reindex(R_MAIN[:4]).fillna(0).sum() / tot), relx_lead=float(gs.reindex(R_MAIN[4:]).fillna(0).sum() / tot)))
        res.setdefault('gain_share', {})[c] = {k: float(np.mean([x[k] for x in sh])) for k in sh[0]}
    res['forecast'] = R['forecast']['D_minus_C']
    res['forecast_hit'] = dict(row_pred='2 (tie) 0.854', row_actual=main['row'])
    keepc = ['lane', 'molecule_id', 'panel', 'layer', 'cl', 'reach', 'jsib07', 'nspec', 'base'] + list(POS)
    S1[keepc].to_parquet(os.path.join(S.S2, 's2_per_mol.parquet'), index=False)
    FT.jdump(out_p, res, overwrite=False)
    log('wrote', out_p)


def _half_of(F):
    k = F[F.y].assign(k=lambda d: d.mkey.fillna('#' + d.key)).groupby('molecule_id').k.min()
    return {m: zlib.crc32(str(k[m] if m in k.index else m).encode()) % 2 for m in F.molecule_id.unique()}


def ROOT_EV():
    return os.path.join(S.ROOT, 'experiments', 'evidence')
