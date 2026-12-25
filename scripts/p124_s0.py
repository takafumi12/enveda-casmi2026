"""PROP-124 第 0 歩 (.venv、CPU): C (β″_abs・δ = c_rel) の損を、分子 × seed ごとに 基準の漏れ (e2) / 被覆 / A の点 / C の A の列の誤用 / C の選び方 に振り分ける。
規則は experiments/evidence/p124-rule/rules.json の step0・branch・B2pp_gate0 (値を見る前に凍結)。
  - 学習: p123_fit の h_table・train・rel・aprime_swap と p123-rule/trees.json の木の数で 2 腕 × 8 seed を学び直す
          (H0 = p123/pred/ranks.pkl と全分子一致、H2 = TreeSHAP の寄与の和 = raw score)
  - flip: seed ごとに raw score から A の列 (b2_abs: A_a・A_a_rank・A_a_gap / c_rel: A_a_rank・A_a_gap) の寄与を引いた点で並べ直し (FT.ranks と同じ規則)、
          RR_noA ≥ RR_基準 なら flip。A の点 = flip ∧ A_a_rank(C の 1 位の候補) < A_a_rank(正解)、誤用 = flip ∧ それ以外
  - 基準: J lane = v5_J−′ (J-c1np は arm xf、J-c1x は f0〜f4 の RR の平均、p124/v5jp/per_mol.parquet) と v5_J− (同 v5jm)。
          v5_J− 基準の ΔRR = 第 1 項 (C − v5_J−′、4 群 + 得) + 第 2 項 (v5_J−′ − v5_J− = 基準の漏れ)。MM2-A = v5 (s1_per_mol_final の base)
  - 得: 第 1 項の正の側を「A の列の得」(RR_noA ≤ RR_基準) と「C の選び方の得」に
  - 量 = Σ_seed Σ_分子 / 8 (分子相当)。分母 = 第 1 項の負の側の全部。分子の bootstrap 2,000 回で S_Cside の 95% CI → 枝
  - β″_noA: b2_abs から A の 3 列を外して 8 seed (木の数は b2_abs と同じ)、群ごとに損の (分子, seed) が戻る割合 (RR_noA_model ≥ RR_基準)
  - B″ の gate 0: p124_peek と同じ数え (学習の C1・J-c1np の np 型) → m
出力: experiments/evidence/p124-s0/{identity.json, s0.json, noa.json, gate0.json}・data/processed/p124/s0/cases.parquet (分子 × seed の表、git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p124_s0.py
"""
import json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p123_fit as P  # noqa: E402
import p120_fit as FT  # noqa: E402

PR = P.PR
EV = os.environ.get('P124_S0_EV', os.path.join(ROOT, 'experiments/evidence/p124-s0'))   # smoke は scratchpad へ
OUT = os.environ.get('P124_S0_OUT', os.path.join(PR, 'p124/s0'))
SEEDS = [int(x) for x in os.environ.get('P124_S0_SEEDS', '').split(',') if x] or None   # smoke だけ (例 7)
V5JP = os.environ.get('P124_S0_V5JP', os.path.join(PR, 'p124/v5jp/per_mol.parquet'))   # smoke は偽の表を渡せる
LANES = ['j_c1np', 'j_c1x', 'mm2a_0', 'mm2a_1', 'mm2a_2']
MM2A = ['mm2a_0', 'mm2a_1', 'mm2a_2']
ARMS = {'b2_abs': P.F_ABS, 'c_rel': P.F_REL}
A_COLS = ['A_a', 'A_a_rank', 'A_a_gap']
NB, BSEED = 2000, 20261103
GROUPS_L = ['cover', 'A_point', 'A_misuse', 'C_choice']
GROUPS_G = ['A_gain', 'C_gain']
T0 = time.time()
for _p in ('p123/', 'p122/', 'p120/'):
    assert not OUT.startswith(os.path.join(PR, _p))


def log(*a):
    print(f'[p124 s0 {time.time()-T0:.0f}s]', *a, flush=True)


def rank_table(F, s):
    """FT.ranks と同じ規則で、分子ごとの 正解の順位 (0 = 25 本の外) と 1 位の候補の行 index"""
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values, y=F.y.values, i=np.arange(len(F))))
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m').cumcount() + 1
    t = D[D.y & (D.pos <= 25)].groupby('m').pos.min()
    top = D[D.pos == 1].set_index('m').i
    return t, top


def load_lanes():
    L9 = P.lanes9()
    FL = {}
    for l in LANES:
        if l == 'j_c1np':
            F = pd.read_parquet(P.JC1NP)
        elif l == 'j_c1x':
            F = pd.read_parquet(P.JC1X)
        else:
            assert l in L9
            F = pd.read_parquet(os.path.join(P.FEAT120, f'{l}.parquet'))
            F['molecule_id'] = F.molecule_id.astype(str)
            F, _ = P.aprime_swap(F, l)
        F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = P.rel(F, 'molecule_id').reset_index(drop=True)
    return FL


def truth_info(F):
    """分子ごとの正解の行の情報 (A_a_rank の最小・np 型・集合に居るか)"""
    mids = sorted(F.molecule_id.unique())
    Y = F[F.y]
    g = Y.groupby('molecule_id')
    t = pd.DataFrame(index=mids)
    t['in_set'] = pd.Series(True, index=g.size().index).reindex(mids).fillna(False).values.astype(bool)
    t['a_rank'] = g.A_a_rank.min().reindex(mids)
    lib1 = Y.sort_values('lib_rank').groupby('molecule_id').head(1).set_index('molecule_id')
    e1raw = g.e1_raw.max().reindex(mids).fillna(-np.inf)
    b = lambda x: x.reindex(mids).fillna(False).values.astype(bool)
    t['np'] = b((lib1.lib_rank == 1) & (lib1.lib > 0)) & (e1raw < 1).values & ~b(lib1.e1_rank == 1)
    t['truth_e1top'] = b(g.e1_rank.min() == 1)
    t['truth_libtop'] = b((lib1.lib_rank == 1) & (lib1.lib > 0))
    return t


def winner_flag(F, i):
    r = F.iloc[i]
    fl = dict(e1=r.e1_rank == 1, lib=(r.lib_rank == 1) and (r.lib > 0), pc=r.pc_rank == 1, A=r.A_a_rank == 1, fz=r.rank_fz == 1)
    first = next((k for k in ('e1', 'lib', 'pc', 'A', 'fz') if fl[k]), 'other')
    return first, int(sum(bool(v) for v in fl.values()))


def bases():
    """{(lane, base_name): Series(RR, index=molecule_id)}"""
    B = {}
    V = pd.read_parquet(V5JP); V['molecule_id'] = V.molecule_id.astype(str)
    for l in ('j_c1np', 'j_c1x'):
        X = V[V.lane == l].pivot(index='molecule_id', columns='variant', values='r_post')
        B[(l, 'v5jm')] = pd.Series(FT.rr(X.v5jm.values), index=X.index)
        if l == 'j_c1np':
            B[(l, 'v5jp')] = pd.Series(FT.rr(X.xf.values), index=X.index)
        else:
            B[(l, 'v5jp')] = pd.Series(np.mean([FT.rr(X[f'f{k}'].values) for k in range(5)], axis=0), index=X.index)
    # p123 の v5_J− (s1 の基準) と同じか
    V3 = P.v5j_load()
    for l in ('j_c1np', 'j_c1x'):
        d = np.abs(V3[l].reindex(B[(l, 'v5jm')].index).values - B[(l, 'v5jm')].values).max()
        assert d < 1e-12, (l, 'v5jm が p123 の v5_J− と違う', d)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    import p119_score as PS
    S1 = S1[PS.cell_mask(S1, 'C1') & S1.lane.isin(MM2A)]
    for l in MM2A:
        g = S1[S1.lane == l]
        B[(l, 'v5')] = pd.Series(g.base.values, index=g.molecule_id.values)
    return B


def boot_share(num, den, seed=BSEED):
    """num・den: 分子ごとの量。比 Σnum/Σden の分子 bootstrap"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (NB, len(num)))
    b = num[idx].sum(1) / np.where(den[idx].sum(1) != 0, den[idx].sum(1), np.nan)
    return dict(point=float(num.sum() / den.sum()) if den.sum() else None, lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)))


def classify(C, base_rr, leak, ti):
    """C: 分子 × seed の DataFrame (molecule_id, seed, rr_c, rr_noA, top_a_rank)。base_rr: Series。leak: Series か None。ti: truth_info。
    戻り値: 分子 × seed の表に群と量を足したもの"""
    D = C.copy()
    D['rr_b'] = base_rr.reindex(D.molecule_id).values
    assert D.rr_b.notna().all(), '基準に居ない分子'
    D['d1'] = D.rr_c - D.rr_b
    D['leak'] = leak.reindex(D.molecule_id).values if leak is not None else 0.0
    tin = ti.in_set.reindex(D.molecule_id).values
    ta = ti.a_rank.reindex(D.molecule_id).values
    loss, gain = D.d1 < 0, D.d1 > 0
    flip = D.rr_noA >= D.rr_b
    apt = flip & (D.top_a_rank.values < ta)
    grp = np.where(~loss, '', np.where(~tin, 'cover', np.where(flip & apt, 'A_point', np.where(flip, 'A_misuse', 'C_choice'))))
    grp = np.where(gain, np.where(D.rr_noA <= D.rr_b, 'A_gain', 'C_gain'), grp)
    D['grp'] = grp
    D['top1_loss'] = loss & (D.rr_b == 1.0)
    return D


def summarize(D, ti, n_seed, with_leak):
    """群ごとの量 (分子相当) と割合・CI・内訳"""
    mids = sorted(D.molecule_id.unique())
    out = dict(n_mol=len(mids))
    tot = D.d1.sum() / n_seed
    out['d1_total'] = float(tot)
    for g in GROUPS_L + GROUPS_G:
        x = D[D.grp == g]
        out[g] = dict(amount=float(x.d1.sum() / n_seed), n_cases=int(len(x)), n_mol=int(x.molecule_id.nunique()),
                      top1_loss_amount=float(x[x.top1_loss].d1.sum() / n_seed) if g in GROUPS_L else None)
    loss_tot = sum(out[g]['amount'] for g in GROUPS_L)
    out['loss_total'] = float(loss_tot)
    out['gain_total'] = float(sum(out[g]['amount'] for g in GROUPS_G))
    out['top1_loss_total'] = float(D[D.top1_loss].d1.sum() / n_seed)
    for g in GROUPS_L:
        out[g]['share'] = float(out[g]['amount'] / loss_tot) if loss_tot else None
    if with_leak:
        lk = D.drop_duplicates('molecule_id').set_index('molecule_id').leak
        out['leak_term'] = float(lk.sum())
        out['leak_n_up'] = int((lk > 0).sum()); out['leak_n_down'] = int((lk < 0).sum())
    # 分子ごとの量 → bootstrap
    M = D[D.d1 < 0].groupby(['molecule_id', 'grp']).d1.sum().unstack(fill_value=0.0).reindex(mids, fill_value=0.0)
    for g in GROUPS_L:
        if g not in M.columns:
            M[g] = 0.0
    den = M[GROUPS_L].sum(1).values
    out['S_Cside'] = boot_share((M.C_choice + M.A_misuse).values, den)
    out['S_Aside'] = boot_share((M.A_point + M.cover).values, den)
    out['S_misuse_in_Cside'] = float(out['A_misuse']['amount'] / (out['A_misuse']['amount'] + out['C_choice']['amount'])) \
        if (out['A_misuse']['amount'] + out['C_choice']['amount']) else None
    # seed の間の群の一致 (損の (分子, seed) で、分子の最頻の群に一致する割合)
    Lx = D[D.d1 < 0]
    if len(Lx):
        mode = Lx.groupby('molecule_id').grp.agg(lambda s: s.value_counts().index[0])
        out['seed_agree'] = float((Lx.grp.values == mode.reindex(Lx.molecule_id).values).mean())
        out['n_loss_mol'] = int(Lx.molecule_id.nunique())
    # 1 位を取った相手 (損の (分子, seed))
    out['winner'] = {k: float(v / n_seed) for k, v in Lx.groupby('winner').d1.sum().items()}
    out['winner_cases'] = Lx.winner.value_counts().to_dict()
    out['winner_overlap_ge2_cases'] = int((Lx.w_overlap >= 2).sum())
    # 基準側 (基準 1 位の損): 正解が e1・lib の 1 位か
    T1 = Lx[Lx.top1_loss]
    e1t = ti.truth_e1top.reindex(T1.molecule_id).values; lbt = ti.truth_libtop.reindex(T1.molecule_id).values
    out['base_top1_truth_flag'] = dict(e1top=float(T1.d1[e1t].sum() / n_seed), libtop_not_e1=float(T1.d1[~e1t & lbt].sum() / n_seed),
                                       other=float(T1.d1[~e1t & ~lbt].sum() / n_seed))
    # np 型・MSG で層別
    for col in ('np', 'msg'):
        if col not in ti.columns:
            continue
        flag = ti[col].reindex(D.molecule_id).values.astype(bool)
        out[f'by_{col}'] = {str(v): dict(n_mol=int(ti[col].astype(bool).eq(v).sum()),
                                         **{g: float(D[(flag == v) & (D.grp == g)].d1.sum() / n_seed) for g in GROUPS_L + GROUPS_G})
                            for v in (True, False)}
    return out


def gate0(X, base, FL):
    def per_q(F, q):
        t = F[F.y].sort_values('lib_rank').groupby(q).head(1).set_index(q)
        o = pd.DataFrame(index=t.index)
        o['np'] = (t.lib_rank == 1) & (t.lib > 0) & (t.e1_raw.fillna(-np.inf) < 1) & ~(t.e1_rank == 1)
        return o
    T = X[base]
    tr = per_q(T[T.layer == 'C1'], 'qid')
    jn = per_q(FL['j_c1np'], 'molecule_id')
    jx = per_q(FL['j_c1x'], 'molecule_id')
    odds = lambda p: p / (1 - p)
    pt, pj = float(tr.np.mean()), float(jn.np.mean())
    m = odds(pj) / odds(pt)
    return dict(train_C1=dict(n=int(len(tr)), np=int(tr.np.sum()), frac=pt), j_c1np=dict(n=int(len(jn)), np=int(jn.np.sum()), frac=pj),
                j_c1x=dict(n=int(len(jx)), np=int(jx.np.sum()), frac=float(jx.np.mean())), m=float(m), line='m > 1', open=bool(m > 1),
                verdict='B″ は閉じる (m ≤ 1)' if m <= 1 else 'm > 1: info としてだけ走らせる (verdict なし)', peek_m=0.64,
                note='問いごとに正解の行を lib_rank の昇順で 1 行 (p124_peek と同じ)。学習 = h ∪ h_c1″ の base の C1 の問い')


def main():
    import lightgbm as lgb  # noqa: F401
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    TR_ = json.load(open(os.path.join(P.EVR, 'trees.json')))
    X, base, cnt = P.h_table()
    R123 = P.load_rules()
    assert cnt == R123['train']['queries']['counts'], ('学習の問いが p123 の rules と違う', cnt)
    T = X[base].reset_index(drop=True)
    FL = load_lanes()
    g0 = gate0(X, base, FL)
    json.dump(g0, open(os.path.join(EV, 'gate0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('gate0', json.dumps(g0, ensure_ascii=False, default=float))
    TI = {l: truth_info(F) for l, F in FL.items()}
    import p123_v5j_score as VSC
    MSG = VSC.msg_keys()
    # 正解の key (MSG 在否) は v5jp の truth から
    import p124_v5jp_spec as JP  # noqa: F401  (SP.spec の差し替え)
    import p114_spec as SP
    for l in ('j_c1np', 'j_c1x'):
        t = pd.read_parquet(os.path.join(SP.spec('v5jm_' + l)['comp'], 'truth.parquet'))
        T_ = dict(zip(t.molecule_id.astype(str), t.key))
        TI[l]['msg'] = [T_.get(m) in MSG for m in TI[l].index]
    CP = os.path.join(OUT, 'rows_cache.pkl')   # 学習・SHAP の後の表 (後段で落ちたら P124_S0_REUSE=1 で学習を飛ばして直せる)
    if os.environ.get('P124_S0_REUSE') == '1':
        C, idn = pickle.load(open(CP, 'rb'))
        log('学習の表を cache から', CP)
    else:
        C, idn = train_all(T, FL, TR_)
        pickle.dump((C, idn), open(CP, 'wb'))
    json.dump(idn, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('identity', json.dumps({k: (v['n_mismatch'] if k == 'H0' else v['max_abs'], v['pass_']) for k, v in idn.items()}))
    assert idn['H0']['pass_'] and idn['H2']['pass_'], ('H0/H2 が通らない', idn)
    post(C, TI)


def train_all(T, FL, TR_):
    rk123 = pickle.load(open(os.path.join(PR, 'p123/pred/ranks.pkl'), 'rb'))
    rows, H0, H2 = [], {}, {}
    arms = dict(ARMS, b2_noA=[f for f in P.F_ABS if f not in A_COLS])
    for a, feats in arms.items():
        n = TR_['arms']['b2_abs' if a == 'b2_noA' else a]['n_trees']
        acols = [c for c in A_COLS if c in feats]
        aidx = [feats.index(c) for c in acols]
        for sd in (SEEDS or P.SEEDS8):
            bst = P.train(T, feats, sd, n)
            assert bst.current_iteration() == n
            for l, F in FL.items():
                Xf = F[feats]
                prob = bst.predict(Xf)
                t, top = rank_table(F, prob)
                mids = sorted(F.molecule_id.unique())
                if a in ARMS:
                    ref = rk123[(a, sd)]
                    mis = sum(int(t.get(m, 0)) != int(ref.get((l, m), 0)) for m in mids)
                    H0[f'{a}|{l}|{sd}'] = mis
                    raw = bst.predict(Xf, raw_score=True)
                    ct = bst.predict(Xf, pred_contrib=True)
                    H2[f'{a}|{l}|{sd}'] = float(np.abs(ct.sum(1) - raw).max())
                    s_noA = raw - ct[:, aidx].sum(1)
                    tn, _ = rank_table(F, s_noA)
                else:
                    tn = None
                for m in mids:
                    i = int(top.get(m, -1))
                    w, wo = winner_flag(F, i) if i >= 0 else ('none', 0)
                    rows.append((a, l, sd, m, int(t.get(m, 0)), int(tn.get(m, 0)) if tn is not None else -1,
                                 float(F.A_a_rank.iloc[i]) if i >= 0 else np.nan, w, wo, bool(F.y.iloc[i]) if i >= 0 else False))
            log(a, sd, 'done')
    C = pd.DataFrame(rows, columns=['arm', 'lane', 'seed', 'molecule_id', 'r_c', 'r_noA', 'top_a_rank', 'winner', 'w_overlap', 'top_is_truth'])
    C['rr_c'] = FT.rr(C.r_c.values)
    C['rr_noA'] = np.where(C.r_noA >= 0, FT.rr(np.maximum(C.r_noA.values, 0)), np.nan)
    idn = dict(H0=dict(n_mismatch=int(sum(H0.values())), by=H0, pass_=bool(sum(H0.values()) == 0)),
               H2=dict(max_abs=float(max(H2.values())), pass_=bool(max(H2.values()) < 1e-6)))
    return C, idn


def post(C, TI):
    B = bases()
    res = dict(rules='experiments/evidence/p124-rule/rules.json', n_seed=len(SEEDS or P.SEEDS8), cells={})
    noa = dict(cells={})
    allD = []
    for a in ARMS:
        for l in LANES:
            Cl = C[(C.arm == a) & (C.lane == l)]
            for bn in (['v5jp', 'v5jm'] if l.startswith('j_') else ['v5']):
                br = B[(l, bn)]
                Cx = Cl[Cl.molecule_id.isin(br.index)]
                leak = (B[(l, 'v5jp')] - B[(l, 'v5jm')]) if bn == 'v5jp' else None
                D = classify(Cx, br, leak, TI[l])
                s = summarize(D, TI[l], len(SEEDS or P.SEEDS8), leak is not None)
                # H1: 群の和 (+ 漏れ) = ΔMRR (v5_J− 基準なら v5jm、他は自分の基準) × n
                tot_g = sum(s[g]['amount'] for g in GROUPS_L + GROUPS_G)
                ref_b = B[(l, 'v5jm')] if bn == 'v5jp' else br
                dm = float(Cx.rr_c.sum() / len(SEEDS or P.SEEDS8) - ref_b.reindex(sorted(Cx.molecule_id.unique())).sum())
                s['H1'] = dict(sum_groups_plus_leak=float(tot_g + (s.get('leak_term') or 0.0)), delta_rr_sum=dm,
                               diff=float(abs(tot_g + (s.get('leak_term') or 0.0) - dm)))
                s['H1']['pass_'] = bool(s['H1']['diff'] < 1e-9)
                s['delta_mrr_vs_base'] = float(s['d1_total'] / s['n_mol'])
                pv = Cx.pivot(index='seed', columns='molecule_id', values='rr_c')
                s['jpair'] = P.jpair(pv.values, br.reindex(pv.columns).values)   # R2 (C − 基準、分子の bootstrap + seed の τ、p123-s1 と同じ)
                res['cells'][f'{a}|{l}|{bn}'] = s
                D = D.assign(arm=a, lane=l, base=bn)
                allD.append(D)
                # β″_noA (b2_abs の損の群ごとに戻る割合)
                if a == 'b2_abs':
                    Nx = C[(C.arm == 'b2_noA') & (C.lane == l)].set_index(['molecule_id', 'seed']).rr_c
                    Lx = D[D.d1 < 0]
                    back = Nx.reindex(list(zip(Lx.molecule_id, Lx.seed))).values >= Lx.rr_b.values
                    noa['cells'][f'{l}|{bn}'] = {g: dict(n_cases=int((Lx.grp == g).sum()), back=float(back[(Lx.grp == g).values].mean()) if (Lx.grp == g).any() else None)
                                                 for g in GROUPS_L}
                    noa['cells'][f'{l}|{bn}']['mrr_noA'] = float(Nx.groupby(level=0).mean().mean())
                    noa['cells'][f'{l}|{bn}']['mrr_b2_abs'] = float(Cx.rr_c.mean())
                log(a, l, bn, json.dumps(dict(d=s['delta_mrr_vs_base'], loss=s['loss_total'], S_C=s['S_Cside'], H1=s['H1']['pass_'],
                                              **{g: round(s[g]['amount'], 2) for g in GROUPS_L + GROUPS_G}), ensure_ascii=False, default=float))
    H1ok = all(v['H1']['pass_'] for v in res['cells'].values())
    res['H1_all_pass'] = H1ok
    # 枝 (主 = J-c1np の β″_abs、基準 v5_J−′)
    def branch(cell):
        s = res['cells'][cell]['S_Cside']
        if s['lo'] >= 0.6:
            b = 'C'
        elif s['hi'] <= 0.4:
            b = 'A'
        else:
            b = 'mixed'
        return dict(cell=cell, S_Cside=s, branch=b, misuse_half=bool((res['cells'][cell]['S_misuse_in_Cside'] or 0) >= 0.5))
    res['branch_main'] = branch('b2_abs|j_c1np|v5jp')
    res['branch_main_fallback_v5jm'] = branch('b2_abs|j_c1np|v5jm')
    res['branch_lights'] = {c: branch(c) for c in ('c_rel|j_c1np|v5jp', 'b2_abs|j_c1x|v5jp', 'c_rel|j_c1x|v5jp')}
    for a in ARMS:
        # MM2-A は 3 lane を合わせて
        D = pd.concat([d for d in allD if d.arm.iloc[0] == a and d.lane.iloc[0] in MM2A])
        D = D.assign(molecule_id=D.lane + ':' + D.molecule_id)
        ti = pd.concat([TI[l].rename(index=lambda m, l=l: f'{l}:{m}') for l in MM2A])
        s = summarize(D, ti, len(SEEDS or P.SEEDS8), False)
        res['cells'][f'{a}|mm2a|v5'] = s
        res['branch_lights'][f'{a}|mm2a|v5'] = branch(f'{a}|mm2a|v5')
    json.dump(res, open(os.path.join(EV, 's0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    json.dump(noa, open(os.path.join(EV, 'noa.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.concat(allD, ignore_index=True).to_parquet(os.path.join(OUT, 'cases.parquet'), index=False)
    log('branch_main', json.dumps(res['branch_main'], ensure_ascii=False, default=float), 'H1_all', H1ok)
    assert H1ok, 'H1 が通らない'
    log('DONE')


if __name__ == '__main__':
    main()
