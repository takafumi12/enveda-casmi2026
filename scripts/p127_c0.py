"""PROP-127 段 1 (.venv、CPU 16 コア ~15 分): β″_abs の学び直し・守りの部品の検査・まとめた C + 守りの再生・θ の確かめ・帯の登録し直し。
規則は experiments/evidence/p127-rule/rules.json (値を見る前に凍結、commit 26c6f6a)。

  (a) β″_abs 8 seed を p123_fit.train で学び直し text で保存 → S0 (seed ごとの r_c = p123/pred/ranks.pkl、11 lane)・保存と読み直しの予測の一致
  (b) c127.guard を seed ごとの (確率, raw) に掛け (smiles の無い行を残す) → G-p126 (p126/s0/rows.parquet の g_θ・gp_θ と 11 lane × 8 seed × θ 格子でビット一致)
      + smiles の無い行を除く作りとの差の分子
  (c) まとめた C (s̄ = 確率の平均で並べ、r̄ = raw の平均で守りの差) + 守りを 11 lane で再生 (smiles の無い行を除く = NB の作り)
  (d) θ の確かめ (選ぶ半分の格子・読む半分の θ = 1、規則 theta_check)
  (e) 帯の登録し直し (p127_band0.compute) と論点 7 の材料 (p127_r1.compute) をまとめた C + 守りで数え直す・J-c1np の触った分子の数
  (f) 守り off (θ = 0) の list = まとめた C の list (全分子)・ranked_table = p126_s0.ranked (独立の実装) の順・guard の正解の位置 = 位置の算術 (p126 の式)
  (h) θ の境の分子 (|gap − 1| ≤ 8 ULP の和、記述の幅も) を 6 lane で
  ((g) β′ との重なりは PROP-125 の重みが main に入ってから)
出力: experiments/evidence/p127-c0/{identity.json, c0.json, band.json, r1c.json} (集計だけ)・
      data/processed/p127/c0/{models/b2_abs_s<seed>.txt, per_mol.parquet} (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p127_c0.py
"""
import hashlib, json, os, pickle, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p123_fit as P  # noqa: E402
import p124_s0 as S4  # noqa: E402
import p126_s0 as S26  # noqa: E402
import p127_band0 as B0  # noqa: E402
import p127_r1 as R1  # noqa: E402
from c127 import ranked_table, guard, cut, gap_tol  # noqa: E402

PR = P.PR
EV = os.path.join(ROOT, 'experiments/evidence/p127-c0')
OUT = os.path.join(PR, 'p127/c0')
MOD = os.path.join(OUT, 'models')
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p127-rule/rules.json')))
SEEDS = RULES['arm']['seeds']
NT = RULES['arm']['n_trees']
THETA = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf]
TH_LBL = ['0', '0.25', '0.5', '1', '2', '4', 'inf']
V6 = ['mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1']
NB, BSEED = 2000, 20261103
T0 = time.time()


def log(*a):
    print(f'[p127 c0 {time.time()-T0:.0f}s]', *a, flush=True)


def half(m):
    return zlib.crc32(str(m).encode()) % 2


def cap_rr(pos):
    pos = np.asarray(pos, float)
    return np.where((pos >= 1) & (pos <= 25), 1.0 / np.maximum(pos, 1), 0.0)


def frame(F, s, r):
    return pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                             e1top=(F.e1_rank == 1).values, smiles=F.smiles.values, y=F.y.values.astype(bool), _row=np.arange(len(F))))


def tpos(X, mids):
    return X[X.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)


def capped(p):
    p = np.asarray(p)
    return np.where((p >= 1) & (p <= 25), p, 0)


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ---------------------------------------------------------------- (a) 学び直し・S0
def stage_a(FL):
    import lightgbm as lgb
    os.makedirs(MOD, exist_ok=True)
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s1/s1.json')))['H9']
    shas = dict(h=(P.sha_table(os.path.join(P.FEAT120, 'h.parquet')), s1['sha']['h']),
                h_c1pp=(P.sha_table(os.path.join(P.FEATC, 'h_c1.parquet')), s1['sha_h_c1pp']),
                j_c1np=(P.sha_table(P.JC1NP), s1['sha_j_c1np']), j_c1x=(P.sha_table(P.JC1X), s1['sha_j_c1x']))
    sha_ok = {k: bool(a == b) for k, (a, b) in shas.items()}
    assert all(sha_ok.values()), ('学習・panel の入力の sha が p123-s1 と違う', shas)
    X, base, cnt = P.h_table()
    R123 = P.load_rules()
    assert cnt == R123['train']['queries']['counts'], ('学習の問いが p123 の rules と違う', cnt)
    T = X[base].reset_index(drop=True)
    rk123 = pickle.load(open(os.path.join(PR, 'p123/pred/ranks.pkl'), 'rb'))
    PRED = {l: dict(prob=[], raw=[]) for l in FL}
    S0, reload, msha = {}, {}, {}
    for sd in SEEDS:
        bst = P.train(T, P.F_ABS, sd, NT)
        assert bst.current_iteration() == NT
        mp = os.path.join(MOD, f'b2_abs_s{sd}.txt')
        bst.save_model(mp)
        msha[sd] = sha256(mp)
        b2 = lgb.Booster(model_file=mp)
        ref = rk123[('b2_abs', sd)]
        for l, F in FL.items():
            Xf = F[P.F_ABS]
            pr, rw = bst.predict(Xf), bst.predict(Xf, raw_score=True)
            pr2, rw2 = b2.predict(Xf), b2.predict(Xf, raw_score=True)
            reload[f'{l}|{sd}'] = float(max(np.abs(pr - pr2).max(), np.abs(rw - rw2).max()))
            PRED[l]['prob'].append(pr2); PRED[l]['raw'].append(rw2)       # 提出が読むのは保存した text なので読み直しの方を使う
            D = S26.ranked(F, pr2, rw2)
            rc = capped(S26.tpos(D).reindex(sorted(F.molecule_id.unique())).fillna(0).astype(int).values)
            mids = sorted(F.molecule_id.unique())
            S0[f'{l}|{sd}'] = int(sum(int(r) != int(ref.get((l, m), 0)) for m, r in zip(mids, rc)))
        log('seed', sd, 'S0 不一致', sum(v for k, v in S0.items() if k.endswith(f'|{sd}')), 'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
    idn = dict(inputs_sha=dict(values={k: list(v) for k, v in shas.items()}, pass_=all(sha_ok.values()),
                               e1h_sha256=sha256(P.E1H), e1h_mtime=os.path.getmtime(P.E1H),
                               p123_pred_mtime=os.path.getmtime(os.path.join(PR, 'p123/pred/ranks.pkl'))),
               queries=cnt, n_train_rows=int(len(T)),
               S0=dict(n_mismatch=int(sum(S0.values())), n_cells=len(S0), by={k: v for k, v in S0.items() if v}, pass_=bool(sum(S0.values()) == 0)),
               reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0)),
               models={str(sd): dict(path=os.path.relpath(os.path.join(MOD, f'b2_abs_s{sd}.txt'), ROOT), sha256=msha[sd]) for sd in SEEDS},
               num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '0')))
    for l in PRED:
        PRED[l] = {k: np.vstack(v) for k, v in PRED[l].items()}
    return PRED, idn


# ---------------------------------------------------------------- (b) G-p126
def stage_b(FL, PRED):
    R = pd.read_parquet(os.path.join(PR, 'p126/s0/rows.parquet'))
    R = R[R.arm == 'b2_abs'].set_index(['lane', 'seed', 'molecule_id']).sort_index()
    mism = {}
    cause = dict(nosmiles=0, tie=0, other=0)
    nos_diff = {}
    n_cmp = 0
    for l, F in FL.items():
        mids = sorted(F.molecule_id.unique())
        nos_mol = set(F.molecule_id[F.smiles.isna() | (F.smiles.astype(str) == '')])
        for i, sd in enumerate(SEEDS):
            pr, rw = PRED[l]['prob'][i], PRED[l]['raw'][i]
            D = frame(F, pr, rw)
            Rk = ranked_table(D, drop_nosmiles=False)
            Rd = ranked_table(D, drop_nosmiles=True)
            ref = R.loc[(l, sd)].reindex(mids)
            assert ref.r_c.notna().all(), (l, sd, 'p126 の行が無い分子')
            # 同点 (s が同じで key が違う行が 25 本の境・1 位の近くに居る) の分子
            tie_m = set(Rk[Rk.duplicated(['m', 's'], keep=False) & (Rk.pos <= 26)].m)
            for th, lb in zip(THETA, TH_LBL):
                Xg, info = guard(Rk, th)
                g = capped(tpos(Xg, mids).values)
                gp = info.fire.reindex(mids).fillna(False).values.astype(bool)
                bad = (g != ref[f'g_{lb}'].values.astype(int)) | (gp != ref[f'gp_{lb}'].values.astype(bool))
                n_cmp += len(mids)
                if bad.any():
                    bm = [m for m, b in zip(mids, bad) if b]
                    mism[f'{l}|{sd}|{lb}'] = len(bm)
                    for m in bm:
                        cause['nosmiles' if m in nos_mol else ('tie' if m in tie_m else 'other')] += 1
                if lb == '1':
                    Xd, infod = guard(Rd, th)
                    gd = capped(tpos(Xd, mids).values)
                    gpd = infod.fire.reindex(mids).fillna(False).values.astype(bool)
                    dd = (gd != g) | (gpd != gp)
                    nos_diff[f'{l}|{sd}'] = dict(n=int(dd.sum()), rr_sum=float((cap_rr(gd) - cap_rr(g)).sum()),
                                                 mols=[m for m, b in zip(mids, dd) if b][:10])
    n_nos = int(sum(v['n'] for v in nos_diff.values()))
    return dict(n_compared=n_cmp, n_mismatch=int(sum(mism.values())), by=mism, cause=cause,
                pass_=bool(cause['other'] == 0), bit_equal=bool(sum(mism.values()) == 0),
                nosmiles_drop_diff=dict(n_mol_seed=n_nos, rr_sum_total=float(sum(v['rr_sum'] for v in nos_diff.values())),
                                        by={k: v for k, v in nos_diff.items() if v['n']}))


# ---------------------------------------------------------------- (c) まとめた C + 守り
def stage_c(FL, PRED):
    rows, lists, chk = [], {}, {}
    for l, F in FL.items():
        mids = sorted(F.molecule_id.unique())
        sb, rb = PRED[l]['prob'].mean(0), PRED[l]['raw'].mean(0)
        D = frame(F, sb, rb)
        Rk = ranked_table(D, drop_nosmiles=True)
        # (f) 独立の実装 (p126_s0.ranked) と順が同じか (smiles の無い行を先に除いた表で)
        ok = (F.smiles.notna() & (F.smiles.astype(str) != '')).values
        Fo = F[ok].reset_index(drop=True)
        Dp = S26.ranked(Fo, sb[ok], rb[ok])
        a1 = Rk[['m', 'k', 'pos']].reset_index(drop=True)
        a2 = Dp[['m', 'k', 'pos']].reset_index(drop=True)
        same_rank = bool(len(a1) == len(a2) and (a1.values == a2.values).all())
        rec = pd.DataFrame(index=pd.Index(mids, name='molecule_id'))
        base_list = cut(Rk).groupby('m').k.agg(list)
        rec['tpos_c'] = tpos(Rk, mids).values
        for th, lb in zip(THETA, TH_LBL):
            Xg, info = guard(Rk, th)
            rec[f'tpos_{lb}'] = tpos(Xg, mids).values
            rec[f'fire_{lb}'] = info.fire.reindex(mids).fillna(False).values.astype(bool)
            if lb == '0':
                l0 = cut(Xg).groupby('m').k.agg(list)
                chk[l] = dict(off_equal=bool(all(l0.get(m) == base_list.get(m) for m in mids) and len(l0) == len(base_list)), ranked_equal_p126=same_rank)
            if lb == '1':
                lists[l] = cut(Xg).groupby('m').k.agg(list)
                rec['e_pos'] = info.e_pos.reindex(mids).fillna(0).astype(int).values
                rec['gap'] = info.gap.reindex(mids).values
                rec['w_r'] = info.w_r.reindex(mids).values
                rec['e_r'] = info.e_r.reindex(mids).values
                # 位置の算術 (p126 の式) と guard の正解の位置が同じか
                tp, ep, gp_ = rec.tpos_c.values, rec.e_pos.values, rec.gap.values
                prot = (ep > 1) & (gp_ < th)
                npos = np.where(~prot | (tp == 0), tp, np.where(tp == ep, 1, np.where(tp < ep, tp + 1, tp)))
                chk[l]['arith_equal'] = bool((capped(npos) == capped(rec['tpos_1'].values)).all())
                chk[l]['n_list_changed'] = int(sum(lists[l].get(m) != base_list.get(m) for m in mids))
                chk[l]['n_fire'] = int(rec.fire_1.sum())
                assert chk[l]['n_list_changed'] == chk[l]['n_fire'], (l, '発火した分子 ≠ list が変わった分子')
        # 守りの前後で (分子, key) の集合と本数が同じ (25 本の前の表で)
        X1, _ = guard(Rk, 1.0)
        chk[l]['set_equal'] = bool(sorted(zip(X1.m, X1.k)) == sorted(zip(Rk.m, Rk.k)))
        # smiles を残す作り (記述)
        Rk2 = ranked_table(D, drop_nosmiles=False)
        X2, i2 = guard(Rk2, 1.0)
        chk[l]['keep_nosmiles_tpos_diff'] = int((capped(tpos(X2, mids).values) != capped(rec.tpos_1.values)).sum())
        rows.append(rec.reset_index().assign(lane=l))
    C = pd.concat(rows, ignore_index=True)
    return C, chk, lists


def series(C, col):
    return pd.Series(cap_rr(C[col].values), index=pd.MultiIndex.from_arrays([C.lane, C.molecule_id]))


# ---------------------------------------------------------------- (d) θ の確かめ
def stage_d(C):
    import p119_score as PS
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    S1['h'] = S1.molecule_id.map(half)
    Bj = S4.bases()
    rr = {lb: series(C, f'tpos_{lb}') for lb in TH_LBL}
    rc = series(C, 'tpos_c')
    assert np.array_equal(rr['0'].values, rc.values), 'θ = 0 が C と違う'
    keys = {}
    for c in ('C1', 'C2a', 'C2b'):
        s = S1[PS.cell_mask(S1, c)]
        keys[c] = (list(zip(s.lane, s.molecule_id)), s.h.values)
    for l in ('j_c1np', 'j_c1x'):
        b = Bj[(l, 'v5jp')]
        b = b[b.index.isin(set(C.molecule_id[C.lane == l]))]
        keys[l] = ([(l, m) for m in b.index], np.array([half(m) for m in b.index]))
    rng = np.random.default_rng(BSEED)

    def diffs(lb, hs):
        o = {}
        for k, (kk, h) in keys.items():
            sel = np.isin(h, hs)
            kk2 = [x for x, t in zip(kk, sel) if t]
            v = rr[lb].reindex(kk2).values; r = rc.reindex(kk2).values
            assert not np.isnan(v).any() and not np.isnan(r).any(), (k, 'RR が無い分子')
            o[k] = v - r
        return o

    def summ(o, boot=False):
        m = {k: float(v.mean()) for k, v in o.items()}
        m['C1_np'] = (m['j_c1np'] + m['j_c1x']) / 2
        m['D3_tt'] = 0.2 * m['C1_np'] + 0.3 * m['C2a'] + 0.3 * m['C2b']
        m['D3'] = 0.2 * m['C1'] + 0.3 * m['C2a'] + 0.3 * m['C2b']
        if boot:
            bs = {k: np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]) for k, v in o.items()}
            dtt = 0.2 * (bs['j_c1np'] + bs['j_c1x']) / 2 + 0.3 * bs['C2a'] + 0.3 * bs['C2b']
            m['D3_tt_ci'] = [float(np.percentile(dtt, 2.5)), float(np.percentile(dtt, 97.5))]
        m['n'] = {k: int(len(v)) for k, v in o.items()}
        return m
    curve = {lb: dict(choose=summ(diffs(lb, [0])), read=summ(diffs(lb, [1])), both=summ(diffs(lb, [0, 1]))) for lb in TH_LBL}
    ch = {lb: curve[lb]['choose']['D3_tt'] for lb in TH_LBL}
    best = max(ch.values())
    sel = next(lb for lb in TH_LBL if ch[lb] >= best - 1e-12)
    max_is_zero = not any(ch[lb] > ch['0'] + 1e-12 for lb in TH_LBL if lb != '0')
    rd1 = summ(diffs('1', [1]), boot=True)
    b_ok = bool(rd1['D3_tt'] > 0 and not max_is_zero)
    fire = {lb: dict(all=float(C[f'fire_{lb}'].mean()), j_c1np=float(C[C.lane == 'j_c1np'][f'fire_{lb}'].mean()),
                     by_lane={l: float(x[f'fire_{lb}'].mean()) for l, x in C.groupby('lane')}) for lb in TH_LBL}
    signs = dict(C1_np_pos=bool(rd1['C1_np'] > 0), C2b_neg=bool(rd1['C2b'] < 0))
    return dict(choose_D3_tt=ch, argmax=sel, max_is_zero=bool(max_is_zero), read_theta1=rd1, b_pass=b_ok,
                a_note=(None if sel == '1' else dict(argmax=sel, diff_vs_theta1=float(ch[sel] - ch['1']))),
                curve=curve, fire=fire, signs_read_theta1=signs, rule=RULES['theta_check'])


# ---------------------------------------------------------------- (h) θ の境
def stage_h(C):
    out = {}
    X = C[C.lane.isin(V6) & (C.e_pos >= 2)].copy()
    tol = gap_tol(X.w_r.values, X.e_r.values)
    d = np.abs(X.gap.values - 1.0)
    out['n_mol_e_below_top'] = int(len(X))
    out['tol_max'] = float(tol.max()) if len(tol) else None
    out['ulp_border'] = dict(n=int((d <= tol).sum()), mols=list(map(str, (X.lane + ':' + X.molecule_id)[d <= tol])))
    for w in (1e-9, 1e-6, 1e-3, 1e-2):
        out[f'within_{w:g}'] = int((d <= w).sum())
    out['by_lane_1e-3'] = {l: int((np.abs(x.gap - 1) <= 1e-3).sum()) for l, x in X.groupby('lane')}
    Y = C[C.e_pos >= 2]
    out['neg_gap'] = dict(n=int((Y.gap < 0).sum()), by_lane={l: int((x.gap < 0).sum()) for l, x in Y.groupby('lane')},
                          note='s̄ では w が上だが r̄ では e が上 (θ > 0 の全てで発火、θ = 0 は定義で off)')
    return out


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    FL = S26.load_lanes()
    log('lanes', {l: len(F) for l, F in FL.items()})
    PRED, idn = stage_a(FL)
    log('S0', idn['S0']['n_mismatch'], 'reload', idn['reload']['max_abs'], 'sha', idn['inputs_sha']['pass_'])
    idn['G_p126'] = stage_b(FL, PRED)
    log('G-p126', json.dumps({k: v for k, v in idn['G_p126'].items() if k != 'by'}, ensure_ascii=False, default=float)[:600])
    C, chk, lists = stage_c(FL, PRED)
    idn['agg_checks'] = chk
    idn['agg_checks_all'] = {k: bool(all(v[k] for v in chk.values())) for k in ('off_equal', 'ranked_equal_p126', 'arith_equal', 'set_equal')}
    json.dump(idn, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    C.to_parquet(os.path.join(OUT, 'per_mol.parquet'), index=False)
    pickle.dump(lists, open(os.path.join(OUT, 'lists_theta1.pkl'), 'wb'))
    log('agg checks', idn['agg_checks_all'])
    res = dict(rules='experiments/evidence/p127-rule/rules.json', n_seed=len(SEEDS))
    res['d'] = stage_d(C)
    log('θ check', res['d']['argmax'], 'b_pass', res['d']['b_pass'], 'read θ=1 D3_tt', res['d']['read_theta1']['D3_tt'], res['d']['read_theta1']['D3_tt_ci'])
    res['h'] = stage_h(C)
    log('θ 境', json.dumps(res['h'], default=str)[:400])
    # (e) 帯と論点 7 の材料
    c = series(C, 'tpos_c'); g = series(C, 'tpos_1')
    fire = pd.Series(C.fire_1.values.astype(float), index=c.index)
    src = dict(rows='data/processed/p127/c0/per_mol.parquet (まとめた C: s̄ で並べ r̄ で守りの差、smiles の無い行を除く)', theta=1.0,
               j_base='v5_J−′ (p124/v5jp)', note='まとめた C + 守り (提出と同じ作り) の 1 本の list')
    band = B0.compute(c, g, fire, src=src)
    band.pop('_D')
    json.dump(band, open(os.path.join(EV, 'band.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    r1 = R1.compute(g, c, check=False, inputs='data/processed/p127/c0/per_mol.parquet (まとめた C + 守り θ = 1) − v5 (J は v5_J−′)')
    L = r1.pop('_L')
    json.dump(r1, open(os.path.join(EV, 'r1c.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    touched = {}
    for k in ('j_c1np', 'j_c1x'):
        x = L[k]
        touched[k] = dict(all=int((np.abs(x.dg) > 1e-12).sum()), read=int((np.abs(x[x.h == 1].dg) > 1e-12).sum()), n=int(len(x)), n_read=int((x.h == 1).sum()),
                          note='Δrr ≠ 0 の分子 (対 v5_J−′) = list が公式 key で変わった分子の下限')
    res['touched'] = touched
    # P2: まとめた C − seed の RR の平均 (守りなし、対 v5)
    b0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p127-band0/band0.json')))
    res['P2'] = dict(agg=band['parts']['C_minus_v5_all'], seedavg=b0['parts']['C_minus_v5_all'],
                     dD3=float(band['parts']['C_minus_v5_all']['D3'] - b0['parts']['C_minus_v5_all']['D3']),
                     dD3_tt=float(band['parts']['C_minus_v5_all']['D3_tt'] - b0['parts']['C_minus_v5_all']['D3_tt']))
    res['P2']['pass_'] = bool(abs(res['P2']['dD3']) <= 0.005)
    json.dump(res, open(os.path.join(EV, 'c0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    bb = band['band_vs_alpha_d']
    log('band center %+.4f ±%.4f LB %.3f〜%.3f' % (bb['center'], bb['half_width'], *bb['lb']), 'P2 dD3 %+.4f' % res['P2']['dD3'])
    log('fstar read', r1['res']['read']['fstar_dg']['two_layer|c1np|c2b'], 'J-c1np read', r1['res']['read']['layer']['j_c1np'])
    log('DONE')


if __name__ == '__main__':
    main()
