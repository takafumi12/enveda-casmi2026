"""PROP-100: 読む panel の engine 1 単独の list を腕ごとに作り、L1 と記述を数える (.venv、rdkit 2026.3.3、CPU)。

入力: data/processed/p100/eval/{ahmed,own}/<panel>/c*.pkl (p100_rows.py --mode eval)・data/processed/p100/rankers/<arm>.pkl (p100_train.py)
腕: base (ranker_v4b、ahmed の特徴) / repro (ahmed の特徴) / own_d・own_nod・own_d_q25・own_d_q50・own_d_c12 (own の特徴)
list = cell 17 と同じ並べ方 (点の降順 stable → engine key の重複除去 → 60 本 → 知名度 μ 0.15 で pool の候補だけ並べ替え、生成物は位置を固定)
identity I1: ahmed の特徴と ranker_v4b の点が p092 の probe の保存物と一致 (e180_400・mb116)、60 本の list も一致
出力: data/processed/p100/lists/<arm>/<panel>.json (BASE と同じ形: smis・keys・lib_max・scs・forms、git 外)・experiments/evidence/p100-g0/e1.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_score.py
"""
import glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')
AS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
PANELS = ('e180_400', 'mb116', 'jnp_c1')
TRUTH = {'e180_400': 'processed/p033/panels/e180_400/truth.parquet', 'mb116': 'processed/p033/panels/mb116/truth.parquet',
         'jnp_c1': 'processed/p093/diag/jnp_c1/comp/truth.parquet'}
ARMS = {'base': 'ahmed', 'repro': 'ahmed', 'own_d': 'own', 'own_nod': 'own', 'own_d_q25': 'own', 'own_d_q50': 'own', 'own_d_c12': 'own'}
NOD4 = ['model_views__fzABD_gap', 'model_views__fzABD_rank', 'model_views__rank_spread', 'model_views__rank_worst']


def pop_arr():
    def p(name):
        h = sorted(glob.glob(os.path.join(AS, '**', name), recursive=True), key=len)
        assert h, name
        return h[0]
    return np.load(p('pool_lsid.npy')).astype(np.float64) + np.load(p('pool_lpmid.npy')).astype(np.float64)


def order_list(score, r, pop, topn=60, mu=0.15):
    """cell 17 と同じ (BASE の smis・keys・scs・forms を返す)"""
    o = np.argsort(-score, kind='stable')
    seen, idx = set(), []
    for i in o:
        k = r['key'][i]
        if k in seen:
            continue
        seen.add(k); idx.append(int(i))
        if len(idx) >= topn:
            break
    scs = [float(score[i]) for i in idx]
    forms = [r['formula'][i] for i in idx]
    pid = r['pid'][idx]
    if mu > 0 and len(scs) > 1:
        s_ = np.asarray(scs, np.float64); z_ = (s_ - s_.mean()) / (s_.std() + 1e-9)
        isg = pid < 0
        f_ = z_ + mu * np.where(isg, 0.0, pop[np.maximum(pid, 0)])
        pool_i = np.where(~isg)[0]; o_ = np.empty(len(pid), np.int64)
        o_[isg] = np.where(isg)[0]; o_[~isg] = pool_i[np.argsort(-f_[pool_i], kind='stable')]
        idx = [idx[i] for i in o_]; scs = [float(f_[i]) for i in o_]
        forms = [forms[i] + ('|gen' if isg[i] else '') for i in o_]
    return idx, scs, forms


def load_eval(fp, panel):
    fs = sorted(glob.glob(os.path.join(OUT, 'eval', fp, panel, 'c*of*.pkl')))
    if not fs:
        return None, None
    rec, cols = {}, None
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        rec.update({m: r for (m, _), r in d['rec'].items()}); cols = d['meta']['cols']
    return rec, cols


def boot(d, n=20000, seed=100):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def main():
    import lightgbm as lgb
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop = pop_arr()
    RK = {a: pickle.load(open(os.path.join(AS, 'casmi26-v4b-models/ranker_v4b.pkl') if a == 'base' else os.path.join(OUT, 'rankers', f'{a}.pkl'), 'rb'))
          for a in ARMS if a == 'base' or os.path.exists(os.path.join(OUT, 'rankers', f'{a}.pkl'))}
    B = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in RK.items()}
    kc = pickle.load(open(os.path.join(OUT, 'mkey_cache.pkl'), 'rb')) if os.path.exists(os.path.join(OUT, 'mkey_cache.pkl')) else {}
    sys.path.insert(0, HERE)
    def mk(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]
    out = dict(identity={}, panels={}, arms=list(RK))
    lists = {a: {} for a in RK}
    per = []
    for panel in PANELS:
        E = {fp: load_eval(fp, panel) for fp in ('ahmed', 'own')}
        if E['ahmed'][0] is None:
            continue
        T = pd.read_parquet(os.path.join(MAIN, TRUTH[panel]))
        tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
        recA, colsA = E['ahmed']
        # ---- I1 (e180_400・mb116 は p092 の probe と照合)
        if panel in ('e180_400', 'mb116'):
            P92 = {}
            for f in glob.glob(os.path.join(MAIN, 'processed/p092/probe', panel, 'c*of*.pkl')):
                P92.update(pickle.load(open(f, 'rb'))['rec'])
            bp = {}
            for f in glob.glob(os.path.join(MAIN, 'processed/p092/probe', panel, 'c*of*.pkl')):
                bp.update(pickle.load(open(f, 'rb'))['base'])
            mdM = max(float(np.abs(recA[m]['M'] - P92[m]['M']).max()) for m in P92)
            mdS = max(float(np.abs(recA[m]['base_score'] - P92[m]['score']).max()) for m in P92)
            out['identity'][panel] = dict(n=len(P92), n_ours=len(recA), M_maxdiff=mdM, score_maxdiff=mdS)
        for arm, d in RK.items():
            fp = ARMS[arm]
            rec, cols = E[fp]
            if rec is None:
                continue
            pos = {c: i for i, c in enumerate(cols)}
            if fp == 'own':
                pos = {c: i for i, c in enumerate(cols[:-4] + [c + '__nod' for c in NOD4])}
            for m, r in rec.items():
                M = r['M']
                if arm == 'own_nod':
                    X = np.stack([M[:, pos[f + '__nod']] if f in NOD4 else M[:, pos[f]] for f in d['features']], 1)
                else:
                    X = M[:, [pos[f] for f in d['features']]]
                sc = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B[arm]], 0)
                if arm == 'base':
                    assert np.abs(sc - r['base_score']).max() < 1e-6, (panel, m, 'ranker_v4b の点が engine の記録と違う')
                idx, scs, forms = order_list(sc, r, pop)
                lists[arm].setdefault(panel, {})[m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx],
                                                           lib_max=r['lib_max'], scs=scs, forms=forms)
        if panel in ('e180_400', 'mb116'):
            mism = sum(lists['base'][panel][m]['smis'] != bp[m]['smis'] for m in bp)
            out['identity'][panel]['top60_mismatch'] = int(mism)
        # ---- metric key をまとめて並列で (キャッシュ data/processed/p100/mkey_cache.pkl)
        need = sorted({x for arm in RK if panel in lists[arm] for L in lists[arm][panel].values() for x in L['smis']} - set(kc))
        if need:
            from multiprocessing import get_context
            import p100_train as PT
            with get_context('spawn').Pool(nth) as PP:
                ks = [k for part in PP.map(PT._mk, [need[i:i + 500] for i in range(0, len(need), 500)]) for k in part]
            kc.update(zip(need, ks))
            pickle.dump(kc, open(os.path.join(OUT, 'mkey_cache.pkl'), 'wb'))
        # ---- 分子ごとの RR (metric key で重複除去した上位 25 本) と 60 本の被覆
        for arm in RK:
            if panel not in lists[arm]:
                continue
            for m, L in lists[arm][panel].items():
                g, seen = [], set()
                for s in L['smis']:
                    k = mk(s)
                    if k is None or k in seen:
                        continue
                    seen.add(k); g.append(k)
                rank = next((i + 1 for i, k in enumerate(g[:25]) if k == tk[m]), None)
                per.append(dict(panel=panel, arm=arm, mid=m, rr=1.0 / rank if rank else 0.0, in60=tk[m] in g,
                                top1=g[0] if g else None))
    R = pd.DataFrame(per)
    base = R[R.arm == 'base'].set_index(['panel', 'mid'])
    for arm in RK:
        A = R[R.arm == arm].set_index(['panel', 'mid'])
        o = {}
        for panel in A.index.get_level_values(0).unique():
            a_, b_ = A.loc[panel], base.loc[panel].reindex(A.loc[panel].index)
            cov = b_.in60
            d = (a_.rr - b_.rr).values
            o[panel] = dict(n=int(len(a_)), mrr=round(float(a_.rr.mean()), 5), recall_c=round(float(a_.in60.mean()), 4),
                            mrr_given_c_base_cov=round(float(a_.rr[cov].mean()), 5) if cov.any() else None,
                            d_mrr=round(float(d.mean()), 5), ci=boot(d), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()),
                            top1_same=round(float((a_.top1 == b_.top1).mean()), 4))
        if all(p in o for p in ('e180_400', 'mb116')):
            n = o['e180_400']['n'] + o['mb116']['n']
            o['top1_same_516'] = round((o['e180_400']['top1_same'] * o['e180_400']['n'] + o['mb116']['top1_same'] * o['mb116']['n']) / n, 4)
        out['panels'][arm] = o
    os.makedirs(EV, exist_ok=True)
    for arm, P in lists.items():
        for panel, D in P.items():
            os.makedirs(os.path.join(OUT, 'lists', arm), exist_ok=True)
            json.dump(D, open(os.path.join(OUT, 'lists', arm, f'{panel}.json'), 'w'))
    R.to_parquet(os.path.join(OUT, 'e1_per_molecule.parquet'), index=False)
    json.dump(out, open(os.path.join(EV, 'e1.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
