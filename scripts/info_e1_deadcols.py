"""info-e1-deadcols: engine 1 の ranker (δ′ の 141 列・Ahmed の ranker_v4b の 160 列) で情報を持たない列を洗い出し、
el の 5 列を抜いた/0 にしたときの順位の変化を Ahmed の行 (p100 rows/ahmed = fpnet_full1 の元素の頭あり) で測る (.venv、CPU)。

--stage table : 列ごとの統計を源ごとに (非ゼロの割合・値の種類・std・group の中で値が動く割合) と両 ranker の gain 割合
                源: own_rows (δ′ の ranker p2nodv_s11 の学習行 = P2 s11、6,694 group) / dprime_<panel> (δ′ の推論の capture、p111) /
                    ahmed_rows (p100 rows/ahmed、H ∪ J-e180 の c1-c3、Ahmed の engine 1 の特徴) / ahmed_<panel> (p100 eval/ahmed)
                → experiments/evidence/info-e1-deadcols/table.json・table.csv (列の統計だけ、分子ごとの値は出さない)
--stage ablate: Ahmed の行で ranker_v4b と同じ設定・500 round で学び直す。腕: noel (el の 5 列を除く 155 列、seed 0-3) /
                floor (160 列、seed 4-7)。対照 = repro (p100 の rankers/repro.pkl、160 列、seed 0-3)。さらに v4b_el0 (ranker_v4b に
                el の 5 列を 0 で入れる = 推論だけ 0 にした配線の切れの模擬)。読む panel = p100 eval/ahmed の e180_400・mb116・jnp_c1、
                list は p100_score.order_list (60 本・知名度 μ 0.15)、RR@25 は casmi.metric の key で重複除去
                → experiments/evidence/info-e1-deadcols/ablate.json (分子ごとの表は data/processed/info_e1_deadcols/ 、git 外)
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_e1_deadcols.py --stage table|ablate
"""
import argparse, glob, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/info-e1-deadcols')
OUTD = os.path.join(MAIN, 'processed/info_e1_deadcols')
P100 = os.path.join(MAIN, 'processed/p100')
V4B = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/ranker_v4b.pkl')
OWN = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p103-own/p103_p2nodv_s11.pkl')
EL5 = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))


def gain_share(path):
    import lightgbm as lgb
    r = pickle.load(open(path, 'rb'))
    f = list(r['features'])
    g = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in r['boosters']], 0)
    return f, dict(zip(f, (g / g.sum()).tolist()))


def col_stats(blocks, feats):
    """blocks: [(M (n, len(feats)) float32)] の group ごとの行列。列ごとの統計"""
    M = np.concatenate(blocks)
    assert np.isfinite(M).all()
    out = {}
    for j, f in enumerate(feats):
        x = M[:, j]
        nz = float(np.mean(x != 0))
        vals, cnt = np.unique(x, return_counts=True)
        top = float(cnt.max() / len(x))
        var_in = float(np.mean([b[:, j].max() > b[:, j].min() for b in blocks if len(b) > 1]))
        out[f] = dict(nz=round(nz, 5), n_uniq=int(min(len(vals), 10 ** 6)), mode_share=round(top, 5), std=float(x.std()),
                      grp_varies=round(var_in, 4), mn=float(x.min()), mx=float(x.max()))
    return out, int(len(M)), len(blocks)


def stage_table():
    import p111_train as PT1
    import p111_score as SC
    f_own, g_own = gain_share(OWN)
    f_v4b, g_v4b = gain_share(V4B)
    assert len(f_own) == 141 and len(f_v4b) == 160 and set(f_own) <= set(f_v4b)
    src = {}
    # own_rows: δ′ の ranker の学習行
    X, y, g, k = PT1.cur_rows(f_own)
    st = np.r_[0, np.cumsum(PT1.gsizes(g))]
    src['own_rows'] = (f_own, [X[st[i]:st[i + 1]] for i in range(len(st) - 1)])
    # dprime_<panel>: δ′ の推論の capture
    for pn in ('mm2a', 'mm2a_tims300', 'jnp_c1', 'mm2b_k0'):
        d = SC.feats111(pn)
        pos = {c: i for i, c in enumerate(d['cols'])}
        src[f'dprime_{pn}'] = (f_own, [r['M'][:, [pos[f] for f in f_own]].astype(np.float32) for r in d['mol'].values()])
    # ahmed_rows / ahmed_<panel>: Ahmed の engine 1 の特徴 (fpnet_full1・fe_A/B/D)
    fs = sorted(glob.glob(os.path.join(P100, 'rows/ahmed/rows/c*of*.pkl'))); assert len(fs) == 24, len(fs)
    bl, cols = [], None
    for fn in fs:
        d = pickle.load(open(fn, 'rb')); cols = d['meta']['cols']; pos = {c: i for i, c in enumerate(cols)}
        bl += [r['M'][:, [pos[f] for f in f_v4b]] for r in d['rec'].values()]
    src['ahmed_rows'] = (f_v4b, bl)
    for pn in ('e180_400', 'mb116', 'jnp_c1'):
        bl = []
        for fn in sorted(glob.glob(os.path.join(P100, 'eval/ahmed', pn, 'c*of*.pkl'))):
            d = pickle.load(open(fn, 'rb')); pos = {c: i for i, c in enumerate(d['meta']['cols'])}
            bl += [r['M'][:, [pos[f] for f in f_v4b]] for r in d['rec'].values()]
        assert bl, pn
        src[f'ahmed_{pn}'] = (f_v4b, bl)
    T, meta = {}, {}
    for s, (feats, bl) in src.items():
        st_, n, ng = col_stats(bl, feats)
        T[s] = st_; meta[s] = dict(n_rows=n, n_groups=ng, n_feat=len(feats))
        print('[table]', s, meta[s], flush=True)
    rows = []
    for f in f_v4b:
        r = dict(feature=f, in_own=f in f_own, gain_own=round(g_own.get(f, float('nan')), 5), gain_v4b=round(g_v4b[f], 5))
        for s in src:
            if f in T[s]:
                r[f'nz__{s}'] = T[s][f]['nz']; r[f'uniq__{s}'] = T[s][f]['n_uniq']; r[f'mode__{s}'] = T[s][f]['mode_share']
                r[f'grpvar__{s}'] = T[s][f]['grp_varies']
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(EV, exist_ok=True)
    df.to_csv(os.path.join(EV, 'table.csv'), index=False)
    # 情報を持たない列: 全部 0 / 値が 1 種類 (源ごと)。ほぼ定数: 最頻値の割合 ≥ 0.999
    dead = {s: [f for f in T[s] if T[s][f]['n_uniq'] == 1] for s in src}
    near = {s: [f for f in T[s] if T[s][f]['n_uniq'] > 1 and T[s][f]['mode_share'] >= 0.999] for s in src}
    grpconst = {s: [f for f in T[s] if T[s][f]['n_uniq'] > 1 and T[s][f]['grp_varies'] == 0] for s in src}
    json.dump(dict(meta=meta, dead=dead, near_const=near, group_const=grpconst, stats=T,
                   gain_own_zero=[f for f in f_own if g_own[f] == 0], gain_v4b_zero=[f for f in f_v4b if g_v4b[f] == 0],
                   gain_v4b_el={f: round(g_v4b[f], 5) for f in EL5}),
              open(os.path.join(EV, 'table.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(dead=dead, near_const=near), ensure_ascii=False), flush=True)


def stage_ablate():
    import lightgbm as lgb
    import p100_train as PT
    import p100_score as PS
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    RK = pickle.load(open(V4B, 'rb')); f160 = list(RK['features'])
    params = dict(RK['params']); params.update(num_threads=NTH, deterministic=True, force_row_wise=True, verbose=-1)
    Q = pd.read_parquet(os.path.join(P100, 'queries.parquet')); Q = Q[Q['drop'] == ''].reset_index(drop=True)
    rec, metas = PT.load_rows('ahmed')
    cols = metas[0]['cols']
    Y, _ = pickle.load(open(os.path.join(P100, 'labels_ahmed.pkl'), 'rb'))
    os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    arms = {'repro': (f160, (0, 1, 2, 3)), 'noel': ([f for f in f160 if f not in EL5], (0, 1, 2, 3)), 'floor': (f160, (4, 5, 6, 7))}
    B = {}
    rep = pickle.load(open(os.path.join(P100, 'rankers/repro.pkl'), 'rb'))
    assert list(rep['features']) == f160
    B['repro'] = (f160, [lgb.Booster(model_str=s) for s in rep['boosters']])
    B['v4b'] = (f160, [lgb.Booster(model_str=s) for s in RK['boosters']])
    info = {}
    for arm in ('noel', 'floor'):
        feats, seeds = arms[arm]
        cache = os.path.join(OUTD, f'rk_{arm}.pkl')
        if os.path.exists(cache):
            bs = pickle.load(open(cache, 'rb'))
        else:
            X, y, g, keys = PT.matrix(rec, Y, cols, feats, set(Q.molecule_id), ('c1', 'c2', 'c3'), 'd')
            assert len(keys) == 6694, len(keys)
            gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
            t0 = time.time(); bs = []
            for s in seeds:
                p = dict(params, seed=s, bagging_seed=s, feature_fraction_seed=s)
                ds = lgb.Dataset(X, label=y, group=gs, feature_name=feats, free_raw_data=False)
                bs.append(lgb.train(p, ds, num_boost_round=int(RK['rounds'])).model_to_string())
            pickle.dump(bs, open(cache, 'wb'))
            info[arm] = dict(n_rows=int(len(y)), n_groups=len(keys), secs=round(time.time() - t0, 1))
            print('[ablate train]', arm, info[arm], flush=True)
        B[arm] = (feats, [lgb.Booster(model_str=s) for s in bs])
    del rec
    pop = PS.pop_arr()
    kc = pickle.load(open(os.path.join(P100, 'mkey_cache.pkl'), 'rb'))
    def mk(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]
    per = []
    el_idx = [f160.index(e) for e in EL5]
    for pn in PS.PANELS:
        recA, colsA = PS.load_eval('ahmed', pn)
        T = pd.read_parquet(os.path.join(MAIN, PS.TRUTH[pn]))
        tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
        pos = {c: i for i, c in enumerate(colsA)}
        for m, r in recA.items():
            X160 = np.ascontiguousarray(r['M'][:, [pos[f] for f in f160]], dtype=np.float32)
            for arm in ('v4b', 'v4b_el0', 'repro', 'noel', 'floor'):
                feats, bs = B['v4b' if arm == 'v4b_el0' else arm]
                if arm == 'v4b_el0':
                    X = X160.copy(); X[:, el_idx] = 0.0
                elif feats is f160:
                    X = X160
                else:
                    X = np.ascontiguousarray(r['M'][:, [pos[f] for f in feats]], dtype=np.float32)
                sc = np.mean([b.predict(X, num_threads=4) for b in bs], 0)
                if arm == 'v4b':
                    assert np.abs(sc - r['base_score']).max() < 1e-6, (pn, m)
                idx, _, _ = PS.order_list(sc, r, pop)
                g, seen = [], set()
                for i in idx:
                    k = mk(r['smiles'][i])
                    if k is None or k in seen:
                        continue
                    seen.add(k); g.append(k)
                rank = next((i + 1 for i, k in enumerate(g[:25]) if k == tk[m]), None)
                per.append(dict(panel=pn, arm=arm, mid=m, rr=1.0 / rank if rank else 0.0, in60=tk[m] in g))
        print('[ablate score]', pn, len(recA), flush=True)
    R = pd.DataFrame(per)
    R.to_parquet(os.path.join(OUTD, 'ablate_per_molecule.parquet'), index=False)
    res = dict(train=info, pairs={})
    for a, b in (('v4b_el0', 'v4b'), ('noel', 'repro'), ('floor', 'repro')):
        o = {}
        for pn in PS.PANELS:
            A = R[(R.arm == a) & (R.panel == pn)].set_index('mid').rr
            Bb = R[(R.arm == b) & (R.panel == pn)].set_index('mid').rr.reindex(A.index)
            d = (A - Bb).values
            o[pn] = dict(n=int(len(d)), mrr_a=round(float(A.mean()), 5), mrr_b=round(float(Bb.mean()), 5), d=round(float(d.mean()), 5),
                         ci=PS.boot(d), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))
        res['pairs'][f'{a}-{b}'] = o
    json.dump(res, open(os.path.join(EV, 'ablate.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['table', 'ablate'])
    a = ap.parse_args()
    {'table': stage_table, 'ablate': stage_ablate}[a.stage]()
