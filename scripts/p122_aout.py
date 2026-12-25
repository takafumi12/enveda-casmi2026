"""PROP-122 段 0c (論点 3 (ii)、.venv・CPU): h_c1′ の A_a・集合 (A_a_inB) を、古い学習の集合から学んだ割りの頭で作る。

学び方は p120_hoof と同じ (p118 の fold_Q・train_table・prm、binary、早期停止なし、木の数は本番の H′ の seed ごとの n_a = 48・54・48・53)。
学習の集合は**古い** H (h ∪ 旧 h_c1、p117/feat) のまま = 判定の lane の A_a (古い H′) と版が揃う。割りは旧の問いの兄弟の塊 (h_c1′ ⊆ h_c1)。
  H8: 作り直した割りの頭が旧 h_c1 の表で p120/a_out/h_c1 の A_a を再現 (|差| の最大 < 1e-9)、h も同じく
  本番: h_c1′ の表 (p122/feat/h_c1、R95) を同じ割りの頭で採点 → a_out の列 (p120/a_out と同じ、n_B = pc_keys + 29、A_a_T は NaN = 本番 H′ の点は作らない)
出力: data/processed/p122/a_out/h_c1.parquet (git 外)、experiments/evidence/p122-s0/aout.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_aout.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p118_score as M  # noqa: E402

S = M.S
NEWFEAT = os.path.join(M.PR, 'p122/feat')
OUT = os.path.join(M.PR, 'p122/a_out')
EV = os.path.join(M.ROOT, 'experiments/evidence/p122-s0')
FEAT_COLS = ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
FLAG_COLS = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']


def ranks(a, br):
    rk = np.empty(len(a), np.int32)
    for s0, e0 in zip(br[:-1], br[1:]):
        o = np.argsort(-a[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
    return rk


def main():
    import lightgbm as lgb
    sc = json.load(open(os.path.join(M.ROOT, 'experiments/evidence/p118-s1/score.json')))
    NA = {int(s): v['n_a'] for s, v in sc['trees']['T'].items()}
    assert sorted(NA) == M.SEEDS4 and all(48 <= v <= 54 for v in NA.values()), NA
    assert S.FEAT.endswith('p117/feat') and not S.TAG
    Q, _ = S.h_queries()                                   # 旧の H の問い (p117/feat の h ∪ h_c1)
    HT = {l: M.load_lane_tagged(l)[0] for l in ('h', 'h_c1')}
    # h_c1′ の表 (同じ読み方・同じ派生の列、FEAT だけ替える)
    S.FEAT = NEWFEAT
    TN, MN = M._orig_load('h_c1')
    S.FEAT = os.path.join(M.PR, 'p117/feat')
    TN['lane'] = 'h_c1'; TN['lib07'] = np.where(TN.lib >= 0.7, TN.lib, 0.0).astype(np.float32)
    assert set(TN.molecule_id) <= set(HT['h_c1'].molecule_id), 'h_c1′ ⊄ h_c1'
    fold_of = dict(zip(Q.molecule_id, Q.cid.map(lambda c: __import__('zlib').crc32(c.encode()) % 5)))
    pred = {l: {sd: np.full(len(T), np.nan, np.float32) for sd in M.SEEDS4} for l, T in list(HT.items()) + [('new', TN)]}   # p120_hoof と同じ dtype (平均の丸めまで再現)
    info = {}
    for k in range(5):
        Qk, evq = M.fold_Q(Q, k)
        Xk, _ = M.train_table(Qk)
        evm = set(evq.molecule_id)
        tr = Xk[~Xk.valid]
        assert not (set(tr.molecule_id) & evm), ('割りの漏れ', k)
        rows = {l: np.where(HT[l].molecule_id.isin(evm).values)[0] for l in HT}
        rows['new'] = np.where(TN.molecule_id.isin(evm).values)[0]
        assert all(fold_of[m] == k for m in TN.molecule_id.values[rows['new']])
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            bst = lgb.train(p, lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w']), num_boost_round=NA[sd])
            assert bst.current_iteration() == NA[sd]
            for l, T in list(HT.items()) + [('new', TN)]:
                if len(rows[l]):
                    pred[l][sd][rows[l]] = bst.predict(T.iloc[rows[l]][M.FEATS])
        info[k] = dict(n_eval_mol=len(evm), n_train_rows=int(len(tr)), rows_eval={l: int(len(r)) for l, r in rows.items()})
        M.log('fold', k, info[k])
    # H8
    h8 = {}
    for l in ('h', 'h_c1'):
        a = np.mean([pred[l][sd] for sd in M.SEEDS4], 0)
        ao = pd.read_parquet(os.path.join(M.PR, 'p120/a_out', f'{l}.parquet'))
        assert (ao.key.values == HT[l].key.values).all()
        h8[l] = dict(n=int(len(a)), max_abs=float(np.max(np.abs(a.astype(np.float32) - ao.A_a.values))),
                     inB_ne=int(((ranks(a.astype(np.float32), M.bnd(HT[l])) <= ao.n_B.values) != ao.A_a_inB.values).sum()))
    M.log('H8', h8)
    assert all(v['max_abs'] < 1e-9 and v['inB_ne'] == 0 for v in h8.values()), ('H8', h8)
    # h_c1′ の a_out
    a = np.mean([pred['new'][sd] for sd in M.SEEDS4], 0).astype(np.float32)
    assert not np.isnan(a).any()
    mi = MN.set_index('molecule_id')
    df = TN[['molecule_id', 'key']].copy()
    df['n_B'] = TN.molecule_id.map(lambda m: len(mi.pc_keys[m] or []) + 29).values.astype(int)
    df['A_a'] = a; df['A_a_rank'] = ranks(a, M.bnd(TN)); df['A_a_inB'] = df.A_a_rank.values <= df.n_B.values
    for c in FEAT_COLS + FLAG_COLS:
        df[c] = TN[c].values
    df['y'] = TN.y.values
    df['A_a_T'] = np.float32(np.nan)
    df['pop'] = TN['pop'].values.astype(np.float32)
    ao_old = pd.read_parquet(os.path.join(M.PR, 'p120/a_out/h_c1.parquet'))
    assert list(df.columns) == list(ao_old.columns), (list(df.columns), list(ao_old.columns))
    os.makedirs(OUT, exist_ok=True)
    df.to_parquet(os.path.join(OUT, 'h_c1.parquet'), index=False)
    def summ(d):
        pos = d.y.values.astype(bool)
        g = d.groupby('molecule_id')
        mp = g.y.any(); mi_ = d[pos & d.A_a_inB.values].molecule_id.unique()
        return dict(rows=int(len(d)), mols=int(d.molecule_id.nunique()), mols_pos=int(mp.sum()), mols_pos_inB=int(len(mi_)),
                    cover=float(len(mi_) / max(1, mp.sum())), inB_rows=int(d.A_a_inB.sum()), n_B_med=float(g.n_B.first().median()))
    out = dict(n_a_by_seed=NA, folds=info, H8=h8, new=summ(df), old=summ(ao_old),
               old_same_mols=summ(ao_old[ao_old.molecule_id.isin(set(df.molecule_id))]), out='data/processed/p122/a_out/h_c1.parquet (git 外)')
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'aout.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    M.log('out', json.dumps({k: out[k] for k in ('H8', 'new', 'old_same_mols')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
