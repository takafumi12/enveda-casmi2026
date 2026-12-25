"""PROP-120 段 1a (論点 3、.venv・CPU): H と h_c1 の集合と H′ の点を兄弟の塊 5 割りの OOF に作り直す。
学び方は `p118_hfix.py` と同じ (p118_score の fold_Q・train_table・prm、binary、早期停止なし、**木の数は本番の H′ と同じ seed ごとの n_a
= 48・54・48・53** に固定、PROP-118 §8-5)。lgb.Dataset は seed ごとに作り直す (2026-11-02 brief)。
出力: data/processed/p120/a_out/{h,h_c1}.parquet (p118 の a_out と同じ列、A_a・A_a_rank・A_a_inB を OOF に差し替え、A_a_T = 元の全 H の点を残す)、
experiments/evidence/p120-s0b/hoof.json (割りごとの本数・集合の在否の変化)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_hoof.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p118_score as M  # noqa: E402

S = M.S
OUT = os.path.join(M.PR, 'p120/a_out')
EV = os.path.join(M.ROOT, 'experiments/evidence/p120-s0b')


def main():
    import lightgbm as lgb
    sc = json.load(open(os.path.join(M.ROOT, 'experiments/evidence/p118-s1/score.json')))
    NA = {int(s): v['n_a'] for s, v in sc['trees']['T'].items()}
    assert sorted(NA) == M.SEEDS4 and all(48 <= v <= 54 for v in NA.values()), NA
    Q, _ = S.h_queries()
    HT = {l: M.load_lane_tagged(l)[0] for l in ('h', 'h_c1')}
    afix = {l: {sd: np.full(len(T), np.nan, np.float32) for sd in M.SEEDS4} for l, T in HT.items()}
    info = {}
    for k in range(5):
        Qk, evq = M.fold_Q(Q, k)
        Xk, _ = M.train_table(Qk)
        evm = set(evq.molecule_id)
        rows = {l: np.where(HT[l].molecule_id.isin(evm).values)[0] for l in HT}
        tr = Xk[~Xk.valid]
        assert 'molecule_id' in tr and not (set(tr.molecule_id) & evm), ('割りの漏れ', k)
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            dtr = lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w'])
            bst = lgb.train(p, dtr, num_boost_round=NA[sd])
            assert bst.current_iteration() == NA[sd]
            for l, T in HT.items():
                if len(rows[l]):
                    afix[l][sd][rows[l]] = bst.predict(T.iloc[rows[l]][M.FEATS])
        info[k] = dict(n_eval_mol=len(evm), n_train_rows=int(len(tr)), rows_eval={l: int(len(r)) for l, r in rows.items()}, trees=NA)
        M.log('fold', k, info[k])
    os.makedirs(OUT, exist_ok=True)
    summ = {}
    for l, T in HT.items():
        a = np.mean([afix[l][sd] for sd in M.SEEDS4], 0)
        assert not np.isnan(a).any(), l
        ao = pd.read_parquet(os.path.join(M.OUT, 'a_out', f'{l}.parquet'))
        assert len(ao) == len(T) and (ao.molecule_id.values == T.molecule_id.values).all() and (ao.key.values == T.key.values).all(), l
        br = M.bnd(T)
        rk = np.empty(len(a), np.int32)
        for s0, e0 in zip(br[:-1], br[1:]):
            o = np.argsort(-a[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
        old_in = ao.A_a_inB.values.copy()
        ao['A_a_T'] = ao.A_a.values
        ao['A_a'] = a.astype(np.float32); ao['A_a_rank'] = rk; ao['A_a_inB'] = rk <= ao.n_B.values
        ao['pop'] = T['pop'].values.astype(np.float32)
        ao.to_parquet(os.path.join(OUT, f'{l}.parquet'), index=False)
        pos = ao.y.values.astype(bool)
        summ[l] = dict(rows=int(len(ao)), mols=int(ao.molecule_id.nunique()), inB_rows=int(ao.A_a_inB.sum()), inB_rows_T=int(old_in.sum()),
                       pos_inB_oof=int((pos & ao.A_a_inB.values).sum()), pos_inB_T=int((pos & old_in).sum()), n_pos=int(pos.sum()),
                       inB_changed_rows=int((old_in != ao.A_a_inB.values).sum()))
        M.log('out', l, summ[l])
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(n_a_by_seed=NA, folds=info, lanes=summ, out='data/processed/p120/a_out (git 外)'), open(os.path.join(EV, 'hoof.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    main()
