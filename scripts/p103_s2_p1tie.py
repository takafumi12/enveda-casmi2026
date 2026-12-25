"""PROP-103 段 2 腕 P1: 「窓の行の並び (同点の割り方) が list を動かす」経路の大きさを、rank の特徴を作り直して測る (.venv、CPU、診断・記述)。

背景 (p103_s2_p1cls_cols.py): 窓の key 集合と SMILES が同じでも M が違う分子は、全部 engine の `_rank_norm` (stable argsort = 同点を行の順で割る)
の 5 列 (mass_ppm_rank・sf_rank・lib_max_rank・fr_rank・ap_rank) の同点の組の中の入れ替え。行の順は pool の pid 順 (窓が複数の質量の区間をつなぐときは区間ごと) で、v2-pool は同じ formula の
中で train の行が COCONUT だけの行より前にある組が 83% (pool_v1 は (mass, key) で 49%)。
腕 (rank の 5 列を、pool の行の元の量が完全に同じ組の中だけで並べ直した順に割り直し (生成物の行は不変)、own3d_fix の ranker で採点し、同じ知名度で list):
  base_keyord : base の行を (mass, key) の順で割り直す (v1 の並びを base に当てる)
  p1_trfirst  : P1 の行を「train の行が先、その中は pid 順」で割り直す (v2 に似せた並び)
検査 (assert): 同点の組の中の rank の値が行の番号の順に増える (行の順で割られている、mass は pool_meta の float64 の質量で組を作る)。
  恒等の並びで割り直すと保存した base・P1 の list に戻る。
出力: experiments/evidence/p103-s2/p1tie.json (panel ごとの engine 1 の list の正解の RR の平均の差 (腕 − base)、base と上位 25 本が同じ分子の数)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1tie.py
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p102_s3 as S3  # noqa: E402
import p103_s2_p1lists as PL  # noqa: E402
from p103_s2_p1cls import rank_of, TOP  # noqa: E402

F, MAIN, P102 = S3.F, S3.MAIN, S3.P102
RANKU = {'mass_ppm_rank': ('mass_ppm', -1), 'sf_rank': ('sf_int', 1), 'lib_max_rank': ('lib_max', 1), 'fr_rank': ('fr_int', 1), 'ap_rank': ('ap', 1)}


def umass(r, pos, mass64):
    """mass_ppm_rank の元の量 -|mass − target| を pool の行だけ float64 で (M は float32 で、同じ formula の質量の端数の差
    (SMILES ごとの和の丸め) が消える)。生成物の行は NaN (入れ替えの対象にしない)"""
    ppm = r['M'][:, pos['mass_ppm']].astype(np.float64)
    p = r['pid']; ok = p >= 0
    mm = mass64[p[ok]]
    j = np.argmax(np.abs(ppm[ok]))
    target = mm[j] / (1 + ppm[ok][j] * 1e-6)
    u = np.full(len(p), np.nan)
    u[ok] = -np.abs(mm - target)
    return u


def rerank(M, r, pos, um, order=None):
    """rank の 5 列を、pool の行の「元の量が完全に同じ組」の中だけで order の順に割り直す (生成物の行・同点でない行は不変)。
    order=None のときは検査だけ: 組の中の rank の値が行の番号の順に増える (= engine の stable argsort が行の順で割った) こと"""
    M = M.astype(np.float64).copy()
    pool = np.where(r['pid'] >= 0)[0]
    newpos = np.empty(len(M), np.int64)
    newpos[np.arange(len(M)) if order is None else order] = np.arange(len(M))
    for c, (u, sg) in RANKU.items():
        x = um[pool] if c == 'mass_ppm_rank' else M[pool, pos[u]]
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        for g in np.where(cnt > 1)[0]:
            idx = pool[inv == g]                       # 行の番号の昇順
            v = M[idx, pos[c]]
            if order is None:
                assert (np.diff(v) > 0).all(), c       # 同点は行の順で割られている
                continue
            M[idx[np.argsort(newpos[idx], kind='stable')], pos[c]] = np.sort(v)
    return M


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
    pop0 = PS.pop_arr()
    pop1 = np.load(os.path.join(PL.POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(PL.POP, 'pool_lpmid.npy')).astype(np.float64)
    m1 = pd.read_parquet(os.path.join(PL.D, 'tables_v1/pool/pool_meta.parquet'), columns=['key', 'mass', 'train_sid'])
    m2 = pd.read_parquet(os.path.join(PL.D, 'tables_v2/pool/pool_meta.parquet'), columns=['key', 'mass', 'train_sid'])
    tr1, tr2 = (m1.train_sid.values >= 0), (m2.train_sid.values >= 0)
    trkeys = set(m2.key.values[tr2])
    d = pickle.load(open(os.path.join(P102, 'rankers', f'{PL.ARM}.pkl'), 'rb'))
    B = [lgb.Booster(model_str=s) for s in d['boosters']]

    def lst(M, r, pop, pos):
        X = M[:, [pos[f] for f in d['features']]]
        sc = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B], 0)
        idx, _, _ = PS.order_list(sc, r, pop)
        return [r['key'][i] for i in idx], [r['smiles'][i] for i in idx]

    out = dict(rank_cols=list(RANKU), panels={})
    for panel in S3.PANELS:
        T = pd.read_parquet(os.path.join(MAIN, PS.TRUTH[panel]))
        tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
        L0 = json.load(open(os.path.join(P102, 'lists', PL.ARM, f'{panel}.json')))
        L1 = json.load(open(os.path.join(PL.OUT, 'lists', f'{panel}.json')))
        recb, cols = F._eval(os.path.join(PL.BASE_SRC, panel))
        recp, _ = F._eval(os.path.join(PL.SRC, panel))
        pos = {c: i for i, c in enumerate(F._cols_own(cols))}
        rr = {a: [] for a in ('base', 'p1', 'base_keyord', 'p1_trfirst')}
        same0 = {a: 0 for a in rr}
        tr_truth = []
        nmono, ngen = 0, 0
        fail = []
        for m in L0:
            t = tk[str(m)]
            rb, rp = recb[m], recp[m]
            nmono += int((np.diff(rb['pid'][rb['pid'] >= 0]) > 0).all())
            ngen += int((rb['pid'] < 0).sum())
            ub, up = umass(rb, pos, m2.mass.values), umass(rp, pos, m1.mass.values)
            try:
                rerank(rb['M'], rb, pos, ub); rerank(rp['M'], rp, pos, up)   # 検査: 同点は行の順で割られている
            except AssertionError as e:
                fail.append((m, str(e))); continue
            idb = np.arange(len(rb['pid'])); idp = np.arange(len(rp['pid']))
            assert lst(rerank(rb['M'], rb, pos, ub, idb), rb, pop0, pos)[0] == L0[m]['keys'], (panel, m, '恒等の並びで base の list に戻らない')
            assert lst(rerank(rp['M'], rp, pos, up, idp), rp, pop1, pos)[0] == L1[m]['keys'], (panel, m, '恒等の並びで P1 の list に戻らない')
            # base を (mass, key) で割り直す
            ob = np.arange(len(rb['pid'])); pp = np.where(rb['pid'] >= 0)[0]          # 生成物 (pid < 0) の行は位置を固定
            ob[pp] = pp[np.lexsort((np.array(rb['key'])[pp], m2.mass.values[rb['pid'][pp]]))]
            Lbk = lst(rerank(rb['M'], rb, pos, ub, ob), rb, pop0, pos)
            # P1 を train の行が先で割り直す (その中は pid 順)
            op = np.arange(len(rp['pid'])); pp = np.where(rp['pid'] >= 0)[0]
            op[pp] = pp[np.argsort(~tr1[rp['pid'][pp]], kind='stable')]
            Lpt = lst(rerank(rp['M'], rp, pos, up, op), rp, pop1, pos)
            for a, (ks, ss) in dict(base=(L0[m]['keys'], L0[m]['smis']), p1=(L1[m]['keys'], L1[m]['smis']),
                                     base_keyord=Lbk, p1_trfirst=Lpt).items():
                rk = rank_of(ks, ss, t, mk)
                rr[a].append(1 / rk if rk else 0.0)
                same0[a] += ks[:TOP] == L0[m]['keys'][:TOP]
            tr_truth.append(t in trkeys)
        n = len(rr['base'])
        print('[p1tie] 再現できない分子', panel, len(fail), fail[:5], flush=True)
        assert len(fail) <= 0.02 * len(L0), (panel, len(fail))
        b = np.array(rr['base'])
        res = {a: dict(mean_rr=round(float(np.mean(v)), 5), d_vs_base=round(float(np.mean(np.array(v) - b)), 5),
                       ci=PS.boot(np.array(v) - b), top25_same_as_base=int(same0[a])) for a, v in rr.items()}
        tt = np.array(tr_truth)
        for a, v in rr.items():
            dv = np.array(v) - b
            res[a]['d_truth_train'] = round(float(dv[tt].mean()), 5) if tt.any() else None
            res[a]['d_truth_nontrain'] = round(float(dv[~tt].mean()), 5) if (~tt).any() else None
        out['panels'][panel] = dict(n=n, n_rank_reproduce_fail=len(fail), fail=fail[:20], base_pid_monotone=nmono, base_gen_rows=ngen, n_truth_train=int(tt.sum()), arms=res)
        print('[p1tie]', panel, json.dumps(res, ensure_ascii=False), flush=True)
    os.makedirs(PL.EV, exist_ok=True)
    json.dump(out, open(os.path.join(PL.EV, 'p1tie.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
