"""PROP-134 段 2 (d) (.venv・CPU 16): H′ (A の頭、arm a = binary・logloss の木の数) を up1 の特徴で学び直し、a_out を作る。

学び方は旧と同じ器を import して使う (作り方は変えない、§2.5):
  T 組 (全 H の頭) = p118_score.train_table・fit_binary・pred_binary (seed 7・17・27・37、木の数 n_a = logloss の曲線に early_stopping の規則)
  H の OOF       = p120_hoof (兄弟の塊 5 割り、p118_score.fold_Q、木の数は T 組の seed ごとの n_a に固定、早期停止の側の行は学ばない)
  h_c1 (R95x)    = p122_aout (写しを除かない h_c1 で学んだ割りの頭で採点、δ の学習の問いの h_c1 = p123 の型)
  lane の a_out  = p118_score.stage_aout (T 組の点の 4 seed 平均、n_B は H・J 型 = pc_keys + 29、守り = v5 の run の n_U)
特徴の表 (p117_feat の出力) の場所だけを替える (S.fpath を lane ごとの dir へ)。
  --mode identity : 旧の表 (p117/feat) で T 組の n_a = p118-s1 の 48・54・48・53、mb32 の A_a = p118/a_out/mb32、
                    h の OOF の A_a = p120/a_out/h を確かめる (|差| の最大 < 1e-6、集合 A_a_inB の不一致 0)
  --mode run      : up1 の表。h = p134/feat117/h、学習の h_c1 = p134/feat117_hc1raw/h_c1 (写しを除かない、旧 H′ の学習の問いの型)、
                    採点だけの h_c1 (R95x) = p134/feat117/h_c1、lane = ev1・mm2a_0〜2・mb32・e180_400・e180_rest1172
出力: data/processed/p134/a_out/<lane>.parquet (git 外、h・h_c1 は p120/a_out と同じ列、lane は p118/a_out と同じ列)、
      experiments/evidence/p134-feat/hprime[_identity].json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/hprime.py --mode identity|run
"""
import argparse, json, os, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, SC); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p118_score as M  # noqa: E402

S = M.S
PR = M.PR
P134 = os.path.join(PR, 'p134')
EVD = os.path.join(ROOT, 'experiments/evidence/p134-feat')
FEAT_COLS = ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
FLAG_COLS = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']
GUARD = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
NA_OLD = {7: 48, 17: 54, 27: 48, 37: 53}
T0 = time.time()


def log(*a):
    print(f'[p134 hprime {time.time() - T0:.0f}s]', *a, flush=True)


def ranks(a, br):
    rk = np.empty(len(a), np.int32)
    for s0, e0 in zip(br[:-1], br[1:]):
        o = np.argsort(-a[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
    return rk


def set_dirs(dmap):
    """lane → 特徴の表の dir。S.fpath を差し替える (load_lane・have が module の global を引く)"""
    def fpath(lane, ext):
        assert lane in dmap, ('dir の決まっていない lane', lane)
        d = dmap[lane]
        return os.path.join(d[0], f'{d[1]}.{ext}') if isinstance(d, tuple) else os.path.join(d, f'{lane}.{ext}')
    S.fpath = fpath
    assert not S.TAG


def prefill_lay():
    """ev1・e180_rest1172 は p117_score.lane_lay が知らない → 先に入れる (無いと ctx_lay が黙って 2 になる)"""
    te = pd.read_parquet(os.path.join(P134, 'panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['ev1'] = S.lay_from_test(te)
    rp = S.R0PM(); s = rp[rp.lane.isin(['rest_0', 'rest_1', 'rest_2'])]
    assert s.molecule_id.is_unique and len(s) == 1172, len(s)
    S._LAY['e180_rest1172'] = dict(zip(s.molecule_id, s.lay))
    S._LAY['h_c1x'] = S.lane_lay('h_c1')                 # 採点だけの h_c1 (R95x) の名。lane_lay は 'h_c1x' を知らない


def load(lane, src_lane=None):
    """lane の表 (p118 の load_lane_tagged と同じ派生の列)。src_lane = fpath の名 (h_c1 の 2 版を分けて読むとき)"""
    T, Mm = M._orig_load(src_lane or lane)
    T['lane'] = lane; T['lib07'] = np.where(T.lib >= 0.7, T.lib, 0.0).astype(np.float32)
    ly = S.lane_lay(src_lane or lane)
    miss = set(Mm.molecule_id) - set(ly)
    assert not miss, (lane, '層 (ctx_lay) の分からない分子', len(miss))
    assert len(T) and (T.fz.abs() > 0).any(), (lane, '表が空か fz が全 0')
    return T, Mm


def n_budget(lane, T, Mm):
    mi = Mm.set_index('molecule_id')
    if lane in ('h', 'h_c1', 'ev1', 'hx', 'rm') or lane in S.JL:      # hx = PROP-133 の試す問い (H 型)、rm = PROP-147 段 3 の R_m の群 (H 型)
        return T.molecule_id.map(lambda m: len(mi.pc_keys[m] or []) + 29).values.astype(int)
    rp = S.R0PM()
    src = ['rest_0', 'rest_1', 'rest_2'] if lane == 'e180_rest1172' else [lane]
    s = rp[rp.lane.isin(src)].set_index('molecule_id')
    nb = T.molecule_id.map(s.n_U)
    assert nb.notna().all(), (lane, 'n_U の無い分子')
    return nb.values.astype(int)


def a_out_df(lane, T, Mm, a, a_T=None, hcols=False):
    df = T[['molecule_id', 'key']].copy()
    df['n_B'] = n_budget(lane, T, Mm)
    df['A_a'] = a.astype(np.float32); df['A_a_rank'] = ranks(df.A_a.values, M.bnd(T)); df['A_a_inB'] = df.A_a_rank.values <= df.n_B.values
    for c in FEAT_COLS + FLAG_COLS:
        df[c] = T[c].values
    df['y'] = T.y.values
    if hcols:
        df['A_a_T'] = np.float32(np.nan) if a_T is None else a_T.astype(np.float32)
        df['pop'] = T['pop'].values.astype(np.float32)
    return df


def summ(d):
    pos = d.y.values.astype(bool)
    mp = d.groupby('molecule_id').y.any()
    mi_ = d[pos & d.A_a_inB.values].molecule_id.unique()
    return dict(rows=int(len(d)), mols=int(d.molecule_id.nunique()), mols_pos=int(mp.sum()), mols_pos_inB=int(len(mi_)),
                cover=float(len(mi_) / max(1, mp.sum())), inB_rows=int(d.A_a_inB.sum()), n_B_med=float(d.groupby('molecule_id').n_B.first().median()))


def main():
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['identity', 'run'], required=True)
    a = ap.parse_args()
    idm = a.mode == 'identity'
    OLD = os.path.join(PR, 'p117/feat')
    if idm:
        set_dirs({l: OLD for l in ('h', 'h_c1', 'mb32')})
        lanes = ['mb32']
    else:
        set_dirs({'h': os.path.join(P134, 'feat117'), 'h_c1': os.path.join(P134, 'feat117_hc1raw'), 'h_c1x': (os.path.join(P134, 'feat117'), 'h_c1'),
                  **{l: os.path.join(P134, 'feat117') for l in ['ev1'] + GUARD}})
        prefill_lay()
        S.H3_UP1 = True       # H3 の J の key を roles_v1 の excl_keys で (up1 の除きと同じ集合、h_c1 の正解の readd は数えない)
        lanes = ['ev1'] + GUARD
    Q, rep = S.h_queries()
    assert set(Q.lane) == {'h', 'h_c1'}, ('H′ の学習の問いに h・h_c1 の両方が要る', Q.lane.value_counts().to_dict())
    tr_h = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    tk = dict(zip(tr_h.molecule_id.astype(str), tr_h.key))
    from casmi.roles import assert_sealed_queries   # FC1・EV1 に塊の単位で (key・塊・Tc ≥ 0.85、考察レビュー S4)
    assert_sealed_queries([tk[m] for m in Q[Q.use].molecule_id], 'H′ の学習の問い', smiles=dict(zip(tr_h.key, tr_h.smiles)))
    res = dict(mode=a.mode, queries=rep, n_q_use=int(Q.use.sum()))
    # ---------------- T 組
    X, info = M.train_table(Q)
    res['train_T'] = info
    log('T 組の学習の表', info['rows'])
    NA, BST = {}, {}
    for sd in M.SEEDS4:
        bb, ib = M.fit_binary(X, sd, 0)
        NA[sd] = int(ib['n_a']); BST[sd] = bb
        log('T fit', sd, dict(n_a=ib['n_a'], n_d=ib['n_d'], n_total=ib['n_total']))
    res['n_a'] = NA; res['n_a_old'] = NA_OLD
    if idm:
        assert NA == NA_OLD, ('identity: T 組の n_a が p118-s1 と違う', NA)
    del X

    def predT(T):
        return np.mean([M.pred_binary(BST[sd], T[M.FEATS], [NA[sd]])[NA[sd]].astype(np.float32) for sd in M.SEEDS4], 0)
    od = os.path.join(P134, 'a_out'); os.makedirs(od, exist_ok=True)
    res['lanes'] = {}
    for lane in lanes:
        T, Mm = load(lane)
        df = a_out_df(lane, T, Mm, predT(T))
        if idm:
            ao = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{lane}.parquet'))
            assert (ao.key.values == df.key.values).all()
            res['identity_' + lane] = dict(max_abs=float(np.max(np.abs(ao.A_a.values - df.A_a.values))),
                                           inB_ne=int((ao.A_a_inB.values != df.A_a_inB.values).sum()), nB_ne=int((ao.n_B.values != df.n_B.values).sum()))
            log('identity', lane, res['identity_' + lane])
        else:
            assert list(df.columns) == list(pd.read_parquet(os.path.join(PR, 'p118/a_out/mb32.parquet')).columns)
            df.to_parquet(os.path.join(od, f'{lane}.parquet'), index=False)
        res['lanes'][lane] = summ(df)
        log('lane', lane, res['lanes'][lane])
        del T, df
    # ---------------- H の OOF (p120_hoof・p122_aout の型)
    HT = {'h': load('h'), 'h_c1': load('h_c1')}
    if not idm:
        TN, MN = load('h_c1', 'h_c1x')
        assert set(TN.molecule_id) <= set(HT['h_c1'][0].molecule_id), 'h_c1 (R95x) ⊄ h_c1 (写しを除かない)'
        HT['h_c1x'] = (TN, MN)
    fold_of = dict(zip(Q.molecule_id, Q.cid.map(lambda c: zlib.crc32(c.encode()) % 5)))
    pred = {l: {sd: np.full(len(T), np.nan, np.float32) for sd in M.SEEDS4} for l, (T, _) in HT.items()}
    res['folds'] = {}
    for k in range(5):
        Qk, evq = M.fold_Q(Q, k)
        Xk, _ = M.train_table(Qk)
        evm = set(evq.molecule_id)
        tr = Xk[~Xk.valid]
        assert not (set(tr.molecule_id) & evm), ('割りの漏れ', k)
        rows = {l: np.where(T.molecule_id.isin(evm).values)[0] for l, (T, _) in HT.items()}
        if 'h_c1x' in HT:
            assert all(fold_of[m] == k for m in HT['h_c1x'][0].molecule_id.values[rows['h_c1x']])
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            bst = lgb.train(p, lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w']), num_boost_round=NA[sd])
            assert bst.current_iteration() == NA[sd]
            for l, (T, _) in HT.items():
                if len(rows[l]):
                    pred[l][sd][rows[l]] = bst.predict(T.iloc[rows[l]][M.FEATS])
        res['folds'][k] = dict(n_eval_mol=len(evm), n_train_rows=int(len(tr)), rows_eval={l: int(len(r)) for l, r in rows.items()})
        log('fold', k, res['folds'][k])
        del Xk, tr
    for l, (T, Mm) in HT.items():
        av = np.mean([pred[l][sd] for sd in M.SEEDS4], 0)
        assert not np.isnan(av).any(), (l, 'OOF に穴')
        lane = 'h_c1' if l == 'h_c1x' else l
        df = a_out_df(lane, T, Mm, av, a_T=predT(T), hcols=True)
        if idm:
            ao = pd.read_parquet(os.path.join(PR, 'p120/a_out', f'{l}.parquet'))
            assert (ao.key.values == df.key.values).all()
            res['identity_oof_' + l] = dict(max_abs=float(np.max(np.abs(ao.A_a.values - df.A_a.values))),
                                            inB_ne=int((ao.A_a_inB.values != df.A_a_inB.values).sum()),
                                            max_abs_T=float(np.max(np.abs(ao.A_a_T.values - df.A_a_T.values))))
            log('identity OOF', l, res['identity_oof_' + l])
        else:
            assert list(df.columns) == list(pd.read_parquet(os.path.join(PR, 'p120/a_out/h.parquet')).columns)
            name = {'h': 'h', 'h_c1': 'h_c1raw', 'h_c1x': 'h_c1'}[l]     # δ の h_c1 = R95x (p123 の型)、写しを除かない版は h_c1raw
            df.to_parquet(os.path.join(od, f'{name}.parquet'), index=False)
            res['lanes'][name] = summ(df)
            log('H', name, res['lanes'][name])
    if idm:
        bad = {k: v for k, v in res.items() if k.startswith('identity') and (v['max_abs'] >= 1e-6 or v['inB_ne'] > 0)}
        res['identity_pass'] = not bad
        assert not bad, ('identity の不一致', bad)
    res['secs'] = round(time.time() - T0, 1)
    os.makedirs(EVD, exist_ok=True)
    json.dump(res, open(os.path.join(EVD, f'hprime{"_identity" if idm else ""}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done', json.dumps({k: res[k] for k in ('n_a', 'lanes')}, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
