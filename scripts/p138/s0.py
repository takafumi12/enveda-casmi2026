"""PROP-138 段 0 の本読み (p138-rule で固定した読みのとおり)。

1. pre.py と同じ seed (1380・1381) と塊 cl で bootstrap の重複回数 W と偽の遠い帯を作り直し、rand_T.json と一致を assert
2. 実際の遠い帯 (分子ごとの印 tc_up < 0.70) で K1 の x^F・s^F・z^F と T = sign(ȳ)·(z^F − z^A)、無作為の帯での率 → F>A / F=A / F<A
3. 記述: 対ごとの T、線 0.55 と参照 old の T (0.55 は別 seed 1382 の偽の帯の率も記述)、大きさ |ȳ − 0.35·x̄|、登録した D3_tt、
   K2 (EV1 の 4 腕の LB の順位と A・F・D_EV1 の水準の順位の Kendall の τ)、小さい対の符号、0d の交絡の表
出力: experiments/evidence/p138-s0/s0.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p138/s0.py
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
import pre as PRE  # noqa: E402
from casmi import roles as RO  # noqa: E402

EV = os.path.join(PRE.EVD, 'p138-s0'); os.makedirs(EV, exist_ok=True)
RULE = os.path.join(PRE.EVD, 'p138-rule', 'rule.json')
CUT, W = PRE.CUT, PRE.W
NB, NR = PRE.NB, PRE.NR


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    t0 = time.time()
    rule = json.load(open(RULE))
    for f, h in rule['frozen_inputs'].items():
        assert sha(os.path.join(PRE.EVD, 'p138-pre', f)) == h, f'{f} が登録の後に変わった'
    pre = json.load(open(os.path.join(PRE.EVD, 'p138-pre', 'pre.json')))
    k1 = PRE.load_k1()
    k1['cell'] = np.where(k1.lane == 'mb32', 'C2a', 'C2b')
    keep = PRE.K1_ALL                      # 3 対とも 0b を通った (pre.json の n_k1)
    assert pre['0b']['n_k1'] == 3 and [p['name'] for p in keep] == [x['name'] for x in pre['0b']['k1'] if x['kept']]
    use = pre['0b']['cells_used']; assert use == ['C2a', 'C2b']
    pair_cols = ['d_' + p['pair'] for p in keep]

    # ---- pre.py と同じ bootstrap ----
    rng = np.random.default_rng(PRE.SEED_B)
    B = {}
    for c in use:
        g = k1[k1.cell == c].reset_index(drop=True)
        u, ix, Wc = PRE.boot_counts(g.cl.values, rng)
        B[c] = dict(g=g, u=u, ix=ix, W=Wc, n_c=np.bincount(ix, minlength=len(u)).astype(float))

    def stat_cl(vals, M=None):
        """塊ごとの印 M (R × C)。pre.py の stat と同じ"""
        pt, bs = 0.0, 0.0
        for c in use:
            S = np.bincount(B[c]['ix'], weights=vals[c], minlength=len(B[c]['u'])); n = B[c]['n_c']
            if M is None:
                pt = pt + W[c] * S.sum() / n.sum(); bs = bs + W[c] * (B[c]['W'] @ S) / (B[c]['W'] @ n)
            else:
                Mc = M[c]; pt = pt + W[c] * (Mc @ S) / (Mc @ n)
                den = B[c]['W'] @ (Mc * n).T; assert (den > 0).all()
                bs = bs + W[c] * (B[c]['W'] @ (Mc * S).T) / den
        return pt, bs

    def stat_mol(vals, far):
        """分子ごとの印 far (cell → bool 配列)。同じ W"""
        pt, bs = 0.0, 0.0
        for c in use:
            f = far[c].astype(float)
            S = np.bincount(B[c]['ix'], weights=vals[c] * f, minlength=len(B[c]['u']))
            n = np.bincount(B[c]['ix'], weights=f, minlength=len(B[c]['u']))
            assert n.sum() >= PRE.N_MIN, f'{c}: 遠い帯が {n.sum()} 分子'
            den = B[c]['W'] @ n; assert (den > 0).all(), f'{c}: bootstrap で遠い帯が空'
            pt = pt + W[c] * S.sum() / n.sum(); bs = bs + W[c] * (B[c]['W'] @ S) / den
        return pt, bs

    dbar = {c: B[c]['g'][pair_cols].mean(axis=1).values for c in use}
    ptA, bsA = stat_cl(dbar); sA = float(bsA.std(ddof=1)); zA = float(ptA / sA)
    assert abs(zA - pre['0b']['group']['zA']) < 1e-9, (zA, pre['0b']['group']['zA'])
    ybar = float(np.mean([p['y'] for p in keep])); sgn = float(np.sign(ybar))

    # ---- 偽の遠い帯の作り直し (pre.py の fake と同じ順で rng を進める) ----
    def make_fake(rr_, nfar, R_):
        M = {}
        for c in use:
            u = B[c]['u']; n = B[c]['n_c']; M_ = np.zeros((R_, len(u)))
            for r in range(R_):
                o = rr_.permutation(len(u)); cs = np.cumsum(n[o]); k = int(np.searchsorted(cs, nfar[c])) + 1
                M_[r, o[:k]] = 1.0
            M[c] = M_
        return M
    rr = np.random.default_rng(PRE.SEED_R)
    nfar = {c: pre['0a']['d3_k1_cells'][c]['n_far'] for c in use}
    make_fake(rr, nfar, 100)
    Mr = make_fake(rr, nfar, NR)
    ptR, bsR = stat_cl(dbar, Mr); zR = ptR / bsR.std(axis=0, ddof=1); T_rand = sgn * (zR - zA)
    T_saved = np.array(json.load(open(os.path.join(PRE.EVD, 'p138-pre', 'rand_T.json')))['T_rand'])
    rep_max = float(np.abs(np.round(T_rand, 6) - T_saved).max())
    assert rep_max < 1e-6, f'rand_T の作り直しが合わない {rep_max}'
    print(f'偽の帯の作り直し一致 (max |差| {rep_max:.1e})', flush=True)

    # ---- 本読み ----
    def read(cut, col='tc_up'):
        far = {c: (B[c]['g'][col].values < cut) for c in use}
        nf = {c: int(far[c].sum()) for c in use}
        per = []
        for p, pc in zip(keep, pair_cols):
            v = {c: B[c]['g'][pc].values for c in use}
            pa, ba = stat_cl(v); pf, bf = stat_mol(v, far)
            sa, sf = float(ba.std(ddof=1)), float(bf.std(ddof=1))
            per.append(dict(name=p['name'], y=p['y'], xA=float(pa), sA=sa, zA=float(pa / sa), xF=float(pf), sF=sf, zF=float(pf / sf),
                            T=float(np.sign(p['y']) * (pf / sf - pa / sa)),
                            cells_F={c: float(B[c]['g'][pc].values[far[c]].mean()) for c in use},
                            cells_A={c: float(B[c]['g'][pc].values.mean()) for c in use},
                            cells_near={c: float(B[c]['g'][pc].values[~far[c]].mean()) for c in use}))
        pf, bf = stat_mol(dbar, far); sF = float(bf.std(ddof=1)); zF = float(pf / sF)
        dxb = bf - bsA                                   # 同じ添字の差 F − A
        return dict(cut=cut, ref=col, n_far=nf, xF=float(pf), sF=sF, zF=zF, T=float(sgn * (zF - zA)),
                    xF_minus_xA=float(pf - ptA), xF_minus_xA_ci=[float(x) for x in np.quantile(dxb, [0.025, 0.975])], per_pair=per)
    main_r = read(CUT)
    T = main_r['T']
    p_le, p_ge = float((T_rand <= T).mean()), float((T_rand >= T).mean())
    if T < 0 and p_le <= 0.05:
        verdict = 'F<A'
    elif T > 0 and p_ge <= 0.10:
        verdict = 'F>A'
    else:
        verdict = 'F=A'
    out = dict(prop='PROP-138', id='p138-s0', rule_sha=sha(RULE), rand_T_reproduce_maxabs=rep_max,
               k1=dict(ybar=ybar, sign_y=sgn, xA=float(ptA), sA=sA, zA=zA, main=main_r, T=T, p_rand_le_T=p_le, p_rand_ge_T=p_ge,
                       T_rand_q=dict(zip(['q05', 'q10', 'q50', 'q90', 'q95'], [float(x) for x in np.quantile(T_rand, [0.05, 0.1, 0.5, 0.9, 0.95])])),
                       verdict=verdict))
    print('段 0', json.dumps(dict(T=T, zA=zA, zF=main_r['zF'], xF=main_r['xF'], p_le=p_le, p_ge=p_ge, verdict=verdict), ensure_ascii=False), flush=True)

    # ---- 記述: 0.55・参照 old・大きさ・D3_tt ----
    r055 = read(PRE.CUT2)
    nfar055 = r055['n_far']
    M55 = make_fake(np.random.default_rng(1382), nfar055, NR)
    p5, b5 = stat_cl(dbar, M55); T55r = sgn * (p5 / b5.std(axis=0, ddof=1) - zA)
    r055.update(p_rand_le_T=float((T55r <= r055['T']).mean()), p_rand_ge_T=float((T55r >= r055['T']).mean()),
                T_rand_q50=float(np.median(T55r)), note='記述 (偽の帯は別 seed 1382、判定に使わない)')
    rold = read(CUT, 'tc_old')
    for r in (r055, rold):
        r.pop('per_pair')
    reg = {x['name']: x['registered'] for x in pre['0b']['k1']}
    out['desc'] = dict(cut055=r055, ref_old=rold,
                       magnitude=dict(A=abs(ybar - 0.35 * ptA), F=abs(ybar - 0.35 * main_r['xF']), rho=0.35, note='判定に使わない'),
                       D3_tt_registered={k: v['D3_tt'] for k, v in reg.items()})

    # ---- K2 (EV1 の 4 腕、記述) ----
    ev = pd.read_parquet(os.path.join(PRE.P138, 'tc_ev1.parquet'))
    st = pd.read_parquet(RO.RV / 'structs.parquet', columns=['group_id', 'key', 'role'])
    ev = ev.merge(st[st.role == 'dev'][['group_id', 'key']], on='key', how='left', validate='one_to_one')
    a = pd.read_parquet(os.path.join(PRE.PR, 'p135/lb/c0/ev1_agg.parquet')); b = pd.read_parquet(os.path.join(PRE.PR, 'p137/lb/ev1_mix.parquet'))
    gi = ev.group_id.astype(int); e_id = 'E_' + gi.astype(str); j_id = 'J_' + gi.map(lambda g: f'{g:06d}')
    ev['mid'] = np.where(e_id.isin(set(a.molecule_id)), e_id, j_id)
    X = a.merge(b[['molecule_id', 'NP+g']], on='molecule_id', validate='one_to_one').merge(ev[['mid', 'tc_up', 'tc_old', 'smiles', 'np_score', 'key']],
                                                                                       left_on='molecule_id', right_on='mid', how='left', validate='one_to_one')
    assert len(X) == 1571 and X.tc_up.notna().all()
    X['far'] = X.tc_up < CUT
    lb = {'NP+g': 0.377, 'A_prime+g': 0.370, 'D_r3+g': 0.362, 'C_a+g': 0.361}
    lev = {}
    for arm in lb:
        m = {l: X.loc[X.layer == l, arm].mean() for l in ('C1', 'C2a', 'C2b')}
        mf = {l: X.loc[(X.layer == l) & X.far, arm].mean() for l in ('C2a', 'C2b')}
        lev[arm] = dict(LB=lb[arm], D_EV1=0.2 * m['C1'] + 0.3 * m['C2a'] + 0.3 * m['C2b'], A=0.3 * m['C2a'] + 0.3 * m['C2b'],
                        F=0.3 * mf['C2a'] + 0.3 * mf['C2b'], C1=m['C1'], C2a=m['C2a'], C2b=m['C2b'], C2a_far=mf['C2a'], C2b_far=mf['C2b'])
    arms = list(lb)
    tau = {q: float(kendalltau([lev[k]['LB'] for k in arms], [lev[k][q] for k in arms]).statistic) for q in ('D_EV1', 'A', 'F')}
    out['desc']['K2'] = dict(levels=lev, kendall_tau_vs_LB=tau, note='記述 (論点 7)。NP の得は C1 にあり近さを試さない。|LB の差| が小さく public 124 分子の SE 0.014 の中')

    # ---- 小さい対 (記述): LB に出た版の smoke の分子ごとの列 ----
    s128 = pd.read_parquet(os.path.join(PRE.PR, 'p128/smoke_shift/per_mol.parquet'))
    s130 = pd.read_parquet(os.path.join(PRE.PR, 'p130/smoke_shift/per_mol.parquet'))
    sp = s128.merge(s130[['lane', 'molecule_id', 'nb_off', 'nb_on']], on=['lane', 'molecule_id'], suffixes=('_128', '_130'), validate='one_to_one')
    sp = sp[sp.layer.isin(['C2a', 'C2b'])].merge(k1[['lane', 'molecule_id', 'tc_up']], on=['lane', 'molecule_id'], how='inner', validate='one_to_one')
    assert len(sp) == len(k1), (len(sp), len(k1))
    sp['far'] = sp.tc_up < CUT
    small = []
    for name, y, col in [('δ+守り − δ', 0.011, sp.nb_on_128 - sp.nb_off_128), ('δ_J+守り − δ+守り', -0.003, sp.nb_on_130 - sp.nb_on_128)]:
        A_ = sum(W[l] * col[sp.layer == l].mean() for l in ('C2a', 'C2b'))
        F_ = sum(W[l] * col[(sp.layer == l) & sp.far].mean() for l in ('C2a', 'C2b'))
        small.append(dict(name=name, y=y, A=float(A_), F=float(F_), sign_A_eq_LB=bool(np.sign(A_) == np.sign(y)), sign_F_eq_LB=bool(np.sign(F_) == np.sign(y)),
                          n_moved=int((col.abs() > 1e-12).sum()), n_moved_far=int(((col.abs() > 1e-12) & sp.far).sum())))
    out['desc']['small_pairs'] = dict(pairs=small, src='p128・p130 の smoke_shift/per_mol の nb_on・nb_off (C2 の lane)',
                                      not_done=['束+守り − δ+守り (p129 の smoke に分子ごとの表が無い)', 'D+守り − δ_J+守り (同)'],
                                      note='要確認: 登録した中心との再現はしていない (中心が p127 型の合成または相手が違う)。p130 の nb_on を δ_J+守り と読んだ')

    # ---- 0d 交絡 (EV1 の C2、記述) ----
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    X['mw'] = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in X.smiles]
    fe = pd.read_parquet(os.path.join(PRE.PR, 'p134/feat117/ev1.parquet'), columns=['molecule_id', 'pop', 'f_pool', 'y'])
    g = fe.groupby('molecule_id')
    per = pd.DataFrame(dict(pc_only=g.f_pool.apply(lambda s: float((~s.astype(bool)).mean())), truth_in=g.y.any()))
    tp = fe[fe.y].groupby('molecule_id')['pop'].first().rename('pop_truth')
    X = X.merge(per, left_on='molecule_id', right_index=True, how='left').merge(tp, left_on='molecule_id', right_index=True, how='left')
    cf = {}
    for l in ('C2a', 'C2b'):
        for bnd, m in (('far', X.far), ('near', ~X.far)):
            s = X[(X.layer == l) & m]
            cf[f'{l}|{bnd}'] = dict(n=int(len(s)), mw_med=float(s.mw.median()), np_score_med=float(s.np_score.median()),
                                    pop_truth_med=float(s.pop_truth.median()), n_pop=int(s.pop_truth.notna().sum()),
                                    truth_in_pool=float(s.truth_in.mean()), pc_only_mean=float(s.pc_only.mean()), n_feat=int(s.truth_in.notna().sum()),
                                    rr_aprime_g=float(s['A_prime+g'].mean()))
    out['desc']['confound_0d'] = dict(table=cf, defs=dict(pop_truth='p134/feat117/ev1 の y の行の pop (正解が候補に居る分子だけ)', pc_only='~f_pool の候補の割合 (分子ごと平均)',
                                                      truth_in_pool='候補の表に正解が居る割合'), note='原因でなく相関')
    out['sec'] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(EV, 's0.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float)[:6000])


if __name__ == '__main__':
    main()
