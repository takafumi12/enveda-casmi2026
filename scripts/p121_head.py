"""PROP-121 段 1 (a): 頭 4 本 (全 H の (a) binary、seed 7・17・27・37) の学び直しと N0b (規則 experiments/evidence/p121-rule/rules.json)。

p118_score.stage_run の T 組と同じ学習の表 (train_table(h_queries)) と同じ params で、木の数を p118-s1 score.json の trees.T の n_a に
固定して学び直す (deterministic・同じ seed → 最初の n_a 本は p118 の 1 本の booster と同じ木。valid の Dataset は学習に効かない)。
model は text で保存し、**text から読み直した booster** で 9 lane の特徴の表を予測して、4 本の確率の平均を p118/preds の a と比べる
(N0b: |差| < 1e-6、全行)。NB はこの text を読むので、読み直しの経路ごと確かめる。
出力: data/processed/p121/head/head_s{seed}.txt (git 外、NB の Dataset に入れる元) と experiments/evidence/p121-a0/n0b.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p121_head.py
"""
import hashlib, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p118_score as P  # noqa: E402

S = P.S
OUT = os.path.join(P.PR, 'p121/head')
EV = os.path.join(ROOT, 'experiments/evidence/p121-a0')
LANES9 = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'jnp_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2']
TOL = 1e-6


def main():
    import lightgbm as lgb
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    t0 = time.time()
    sc = json.load(open(os.path.join(ROOT, 'experiments/evidence/p118-s1/score.json')))
    n_a = {int(k): int(v['n_a']) for k, v in sc['trees']['T'].items()}
    assert sorted(n_a) == P.SEEDS4 and [n_a[s] for s in P.SEEDS4] == [48, 54, 48, 53], n_a
    Q, _ = S.h_queries()
    X, info = P.train_table(Q)
    print(f'[p121 head] 学習の表 {info["rows"]} ({time.time()-t0:.0f}s)', flush=True)
    res = dict(feats=P.FEATS, n_a=n_a, lgb=lgb.__version__, rows=info['rows'], models={})
    boosters = {}
    for sd in P.SEEDS4:
        dtr, _ = P.dsets(X, 'w')   # seed ごとに作り直す (bin の境界の標本は data_random_seed = seed に依る。使い回すと最初の seed の bin に固定される)
        bst = lgb.train(P.prm('binary', sd), dtr, num_boost_round=n_a[sd])
        assert bst.current_iteration() == n_a[sd]
        txt = bst.model_to_string(num_iteration=n_a[sd])
        fn = os.path.join(OUT, f'head_s{sd}.txt')
        open(fn, 'w').write(txt)
        b2 = lgb.Booster(model_str=open(fn).read())
        assert b2.num_trees() == n_a[sd], (sd, b2.num_trees())
        boosters[sd] = b2
        res['models'][sd] = dict(file=os.path.relpath(fn, P.PR), sha256=hashlib.sha256(txt.encode()).hexdigest(), trees=n_a[sd])
        print(f'[p121 head] seed {sd} {n_a[sd]} 本 ({time.time()-t0:.0f}s)', flush=True)
    res['lanes'] = {}
    ok = True
    for lane in LANES9:
        T, _ = P.load_lane_tagged(lane)
        pr = pd.read_parquet(os.path.join(P.OUT, 'preds', f'{lane}.parquet'), columns=['molecule_id', 'key', 'a'])
        assert len(pr) == len(T) and (pr.molecule_id.values == T.molecule_id.values).all() and (pr.key.values == T.key.values).all(), lane
        Xe = T[P.FEATS]
        ps = [P.sigmoid(boosters[sd].predict(Xe, raw_score=True)).astype(np.float32) for sd in P.SEEDS4]
        av = np.mean(ps, 0)
        d = np.abs(av.astype(np.float64) - pr.a.values.astype(np.float64))
        r = dict(rows=int(len(T)), max_abs=float(d.max()), n_over=int((d >= TOL).sum()), pass_=bool(d.max() < TOL))
        res['lanes'][lane] = r; ok &= r['pass_']
        print(f'[p121 head] N0b {lane} {r}', flush=True)
    res['N0b_pass'] = bool(ok); res['secs'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(EV, 'n0b.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'[p121 head] N0b {"PASS" if ok else "FAIL"}', flush=True)
    assert ok, 'N0b が通らない (司令へ)'


if __name__ == '__main__':
    main()
