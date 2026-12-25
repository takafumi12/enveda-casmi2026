"""PROP-103 段 2 腕 P1: engine 1 の list (上位 25 本) が base (own3d_fix) から動いた分子を原因の類に分ける (.venv、CPU、記述)。

§1.2 検査 (2) の 4 類のうち engine 1 の段で分けられるもの + 知名度 I10 の差:
  行の類 (base の窓 = BASE_SRC の rec と P1 の窓 = SRC の rec を key で突き合わせる、上から順に当てる):
    set    : 窓の key の集合が違う (候補の増減。pool_v1 だけ / v2 だけの key)
    repr   : 集合は同じで、代表 SMILES が違う key がある (COCONUT の表記の差 2,731 行)
    scoretie : 集合・SMILES が同じで、key ごとの ranker の点が全部同じ (list の同点の割り方だけ)
    same     : 行が完全に同じ (key の列・点とも)
    ranktie  : 集合・SMILES が同じなのに点が違う。p103_s2_p1cls_cols.py で、違うのは engine の `_rank_norm` の 5 列が同点の組の中で
               入れ替わったもの (行の順 = pool の並びで同点を割る) と float の丸め (≤ 1.2e-5) だけと確かめた (外れ 0)。p103_s2_p1tie.py で大きさ
  知名度: P1 の行に元 (dmitrii) の知名度を key で写した list (L1p) が base と同じなら「知名度だけで説明」
各分子で正解 (metric key) の順位 (上位 25 本の中、無ければ 0) の base → P1 の動きと RR の差を数える。
入力: p103_s2_p1lists.py と同じ (lists/own3d_fix・p1/lists・rows_fn の eval・tables_{v1,v2}/pop)
出力: experiments/evidence/p103-s2/p1cls.json (類ごとの分子数・RR の差の和・正解の順位の上下)、分子ごとは data/processed/p103/s2/p1/p1cls_per.json (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1cls.py
"""
import json, os, pickle, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p102_s3 as S3  # noqa: E402
import p103_s2_p1lists as PL  # noqa: E402

F, MAIN, P102 = S3.F, S3.MAIN, S3.P102
D = PL.D
TOP = 25


def scores(rec, d, B, nth, cols):
    pos = {c: i for i, c in enumerate(F._cols_own(cols))}
    out = {}
    for m, r in rec.items():
        X = r['M'][:, [pos[f] for f in d['features']]]
        out[m] = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B], 0)
    return out


def key_best(r, sc):
    """key → (最大の点, その行の SMILES)"""
    kb = {}
    for i, k in enumerate(r['key']):
        if k not in kb or sc[i] > kb[k][0]:
            kb[k] = (float(sc[i]), r['smiles'][i])
    return kb


def rank_of(keys, smis, tk, mk):
    for j, (k, s) in enumerate(zip(keys[:TOP], smis[:TOP])):
        if k == tk or mk(s) == tk:
            return j + 1
    return 0


def main():
    import lightgbm as lgb
    import p100_score as PS
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    kc_path = os.path.join(MAIN, 'processed/p100/mkey_cache.pkl')
    kc = pickle.load(open(kc_path, 'rb')) if os.path.exists(kc_path) else {}

    def mk(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]

    pop0 = PS.pop_arr()                                                       # 元 (dmitrii) の知名度、v2-pool の行順
    pop1 = np.load(os.path.join(PL.POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(PL.POP, 'pool_lpmid.npy')).astype(np.float64)
    m1 = pd.read_parquet(os.path.join(D, 'tables_v1/pool/pool_meta.parquet'), columns=['key', 'pid'])
    m2 = pd.read_parquet(os.path.join(D, 'tables_v2/pool/pool_meta.parquet'), columns=['key', 'pid'])
    assert len(pop0) == len(m2) and len(pop1) == len(m1), (len(pop0), len(m2), len(pop1), len(m1))
    assert (m1.pid.values == np.arange(len(m1))).all() and (m2.pid.values == np.arange(len(m2))).all()
    v2idx = pd.Series(np.arange(len(m2)), index=m2.key.values)
    assert v2idx.index.is_unique
    hit = m1.key.isin(v2idx.index).values
    pop0v1 = pop1.copy()
    pop0v1[hit] = pop0[v2idx.loc[m1.key.values[hit]].values]                 # P1 の行に元の知名度を key で写す (v1 だけの key は自前の値)
    v2keys = set(m2.key.values); v1keys = set(m1.key.values)
    d = pickle.load(open(os.path.join(P102, 'rankers', f'{PL.ARM}.pkl'), 'rb'))
    B = [lgb.Booster(model_str=s) for s in d['boosters']]
    per_all = {}
    out = dict(arm='P1', top=TOP, classes_order=['set', 'repr', 'scoretie', 'same', 'ranktie'], panels={})
    for panel in S3.PANELS:
        T = pd.read_parquet(os.path.join(MAIN, PS.TRUTH[panel]))
        tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
        L0 = json.load(open(os.path.join(P102, 'lists', PL.ARM, f'{panel}.json')))
        L1 = json.load(open(os.path.join(PL.OUT, 'lists', f'{panel}.json')))
        recb, colsb = F._eval(os.path.join(PL.BASE_SRC, panel))
        recp, colsp = F._eval(os.path.join(PL.SRC, panel))
        assert colsb == colsp and set(recb) == set(recp) == set(L0), panel
        sb, sp = scores(recb, d, B, nth, colsb), scores(recp, d, B, nth, colsp)
        cnt, cross, rr = Counter(), Counter(), defaultdict(float)
        tr_move = defaultdict(Counter)
        per = []
        nmis1 = 0
        for m in L0:
            # 写しの同一性: P1 の行 + 自前の知名度 = 保存した P1 の list
            i1, _, _ = PS.order_list(sp[m], recp[m], pop1)
            nmis1 += [recp[m]['key'][i] for i in i1] != L1[m]['keys']
            k0, k1 = L0[m]['keys'][:TOP], L1[m]['keys'][:TOP]
            if k0 == k1:
                cls = 'unmoved'
            else:
                kbb, kbp = key_best(recb[m], sb[m]), key_best(recp[m], sp[m])
                if set(kbb) != set(kbp):
                    cls = 'set'
                elif any(kbb[k][1] != kbp[k][1] for k in kbb):
                    cls = 'repr'
                elif all(abs(kbb[k][0] - kbp[k][0]) < 1e-9 for k in kbb):
                    same_rows = recb[m]['key'] == recp[m]['key']
                    cls = 'same' if same_rows else 'scoretie'
                else:
                    cls = 'ranktie'
            ip, _, _ = PS.order_list(sp[m], recp[m], pop0v1)
            kp = [recp[m]['key'][i] for i in ip][:TOP]
            pop_only = (cls != 'unmoved') and kp == k0
            t = tk[str(m)]
            r0 = rank_of(L0[m]['keys'], L0[m]['smis'], t, mk)
            r1 = rank_of(L1[m]['keys'], L1[m]['smis'], t, mk)
            drr = (1 / r1 if r1 else 0) - (1 / r0 if r0 else 0)
            mv = 'same' if r0 == r1 else ('up' if (r1 and (not r0 or r1 < r0)) else 'down')
            cnt[cls] += 1; rr[cls] += drr; tr_move[cls][mv] += 1
            cross[f'{cls}|pop_only={pop_only}'] += 1
            if cls != 'unmoved':
                per.append(dict(m=str(m), cls=cls, pop_only=bool(pop_only), r0=r0, r1=r1, drr=round(drr, 4),
                                n_add=len(set(kbp) - set(kbb)), n_del=len(set(kbb) - set(kbp)),
                                top1_v1only=bool(k1 and k1[0] in v1keys and k1[0] not in v2keys), truth_v1only=(t in v1keys and t not in v2keys),
                                top1_changed=k0[:1] != k1[:1]))
        assert nmis1 == 0, f'{panel}: P1 の list の写しが合わない {nmis1}'
        n = len(L0)
        mvd = [p for p in per]
        out['panels'][panel] = dict(
            n=n, moved=n - cnt['unmoved'], classes={k: int(v) for k, v in cnt.items()},
            pop_only_cross={k: int(v) for k, v in cross.items()},
            truth_rank_move={k: dict(v) for k, v in tr_move.items()},
            sum_drr={k: round(v, 4) for k, v in rr.items()}, mean_drr_all=round(sum(rr.values()) / n, 5),
            set_detail=dict(n_add_med=float(np.median([p['n_add'] for p in mvd if p['cls'] == 'set'] or [0])),
                            n_del_med=float(np.median([p['n_del'] for p in mvd if p['cls'] == 'set'] or [0]))),
            top1_v1only=sum(p['top1_v1only'] for p in mvd), truth_v1only=sum(p['truth_v1only'] for p in mvd),
            top1_changed=sum(p['top1_changed'] for p in mvd),
            n_truth_moved=sum(p['r0'] != p['r1'] for p in mvd))
        per_all[panel] = mvd                                                  # 分子ごとの表は git 外 (コンペデータの識別子)
        print('[p1cls]', panel, json.dumps({k: out['panels'][panel][k] for k in ('moved', 'classes', 'pop_only_cross', 'truth_rank_move', 'sum_drr', 'mean_drr_all')}, ensure_ascii=False), flush=True)
    os.makedirs(PL.EV, exist_ok=True)
    json.dump(out, open(os.path.join(PL.EV, 'p1cls.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(per_all, open(os.path.join(PL.OUT, 'p1cls_per.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
