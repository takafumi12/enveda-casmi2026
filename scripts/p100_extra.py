"""PROP-100 考察レビュー 1 巡目の追加の数え (.venv、CPU)。判定の線には使わない (記述)。

  --what views   : B4 jnp_c1 の FP の view 単独の正解の窓の MRR (bank・A・B・D、Ahmed 経路 = full1・fe_A・fe_B・fe_D / own 経路 = Q・Q s7・Q s17・fe_D)。
                   MB116 では full1 と Q が同等 (0.632 対 0.630) なので、jnp_c1 で full1 が高ければ np-examples の記憶の候補
  --what pep     : B5 L1 (MB116 の engine 1 単独) の非ペプチド / ペプチド別 (n・MRR・Δ・CI・上/下)。e1.json の l1_by_pep に足す
  --what miss    : R3 正例の無い c1/c2 group (窓の取りこぼし) の query の adduct・極性・装置の内訳 (全 query との比較)
  --what heldout : B6 own-D の行の group 5-fold (query 単位、seed 100) の held-out MRR@25 を query の 25 / 50 / 100% で (学習は 4 seed の平均、
                   ranker_v4b の params。各 fold の学習側を frac で間引き、held-out 側は全部)
出力: experiments/evidence/p100-g0/extra.json (分けて追記)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p100_extra.py --what views,pep,miss,heldout
"""
import argparse, glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')


def boot(d, n=20000, seed=100):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def views():
    import p100_diag as PD
    import p100_score as PS
    from casmi.metric import metric_key
    kc = pickle.load(open(os.path.join(OUT, 'mkey_cache.pkl'), 'rb'))
    T = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
    tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
    out = {}
    for fp in ('ahmed', 'own'):
        rec, cols = PS.load_eval(fp, 'jnp_c1')
        items = []
        for m, r in rec.items():
            y = np.array([(kc[s] if s in kc else metric_key(s)) == tk[m] for s in r['smiles']], np.int8)
            items.append((r['M'], y))
        out[fp] = PD.view_mrr(items, cols)
        print('jnp_c1', fp, out[fp], flush=True)
    return dict(jnp_c1_view_mrr=out)


def pep():
    R = pd.read_parquet(os.path.join(OUT, 'e1_per_molecule.parquet'))
    R = R[R.panel == 'mb116']
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet')).drop_duplicates('molecule_id').set_index('molecule_id')
    R['pep'] = R.mid.map(PM['pep'])
    assert R.pep.notna().all()
    base = R[R.arm == 'base'].set_index('mid')
    out = {}
    for arm in sorted(set(R.arm) - {'base'}):
        A = R[R.arm == arm].set_index('mid')
        o = {}
        for nm, sel in (('nonpep', ~base.pep.astype(bool)), ('pep', base.pep.astype(bool))):
            ids = base.index[sel]
            d = (A.rr.reindex(ids) - base.rr.reindex(ids)).values
            o[nm] = dict(n=int(len(ids)), mrr_base=round(float(base.rr.reindex(ids).mean()), 4), mrr_arm=round(float(A.rr.reindex(ids).mean()), 4),
                         d=round(float(d.mean()), 4), ci=boot(d), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))
        out[arm] = o
    e1 = json.load(open(os.path.join(EV, 'e1.json')))
    e1['l1_by_pep'] = out
    json.dump(e1, open(os.path.join(EV, 'e1.json'), 'w'), indent=1, ensure_ascii=False)
    print('pep', json.dumps(out), flush=True)
    return dict(l1_by_pep=out)


def miss():
    import p100_train as PT
    Q = pd.read_parquet(os.path.join(OUT, 'queries.parquet'))
    Q = Q[Q['drop'] == '']
    Y, _ = pickle.load(open(os.path.join(OUT, 'labels_own.pkl'), 'rb'))
    no = sorted({k[0] for k, y in Y.items() if k[1] == 'c1' and not y.any()})
    te = pd.concat([pd.read_parquet(os.path.join(MAIN, 'processed/p096/panels', p, 'test.parquet')) for p in ('h', 'j_e180')])
    te['molecule_id'] = te.molecule_id.astype(str)
    te['miss'] = te.molecule_id.isin(no)
    hq = te[te.molecule_id.str.startswith('H_')]
    def share(col):
        a = hq[hq.miss][col].value_counts(normalize=True).round(3).head(8).to_dict()
        b = hq[~hq.miss][col].value_counts(normalize=True).round(3).head(8).to_dict()
        return dict(miss=a, kept=b)
    # 1 分子の spectrum の adduct が [M+H]+ だけか / 混ざるか
    g = hq.groupby('molecule_id').agg(miss=('miss', 'first'), n_add=('adduct', 'nunique'), only_mh=('adduct', lambda x: set(x) == {'[M+H]+'}))
    out = dict(n_query_miss=len(no), n_h_query=int(hq.molecule_id.nunique()), adduct=share('adduct'), mode=share('ionization_mode'),
               instrument=share('instrument_type'),
               mixed_adduct_rate=dict(miss=round(float((g[g.miss].n_add > 1).mean()), 3), kept=round(float((g[~g.miss].n_add > 1).mean()), 3)),
               only_mh_rate=dict(miss=round(float(g[g.miss].only_mh.mean()), 3), kept=round(float(g[~g.miss].only_mh.mean()), 3)))
    print('miss', json.dumps(out), flush=True)
    return dict(window_miss=out)


def heldout():
    import lightgbm as lgb
    import p100_train as PT
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    RK = pickle.load(open(os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/ranker_v4b.pkl'), 'rb'))
    feats = list(RK['features'])
    params = dict(RK['params']); params.update(num_threads=nth, deterministic=True, force_row_wise=True, verbose=-1)
    Q = pd.read_parquet(os.path.join(OUT, 'queries.parquet')); Q = Q[Q['drop'] == ''].reset_index(drop=True)
    rec, metas = PT.load_rows('own')
    cols = metas[0]['cols'][:-4] + [c + '__nod' for c in PT.NOD4]
    Y, _ = pickle.load(open(os.path.join(OUT, 'labels_own.pkl'), 'rb'))
    rng = np.random.default_rng(100)
    q = list(Q.molecule_id.values[rng.permutation(len(Q))])
    fold = {m: i % 5 for i, m in enumerate(q)}
    order = list(Q.molecule_id.values[np.random.default_rng(100).permutation(len(Q))])   # p100_train と同じ間引きの順
    out = {}
    for frac in (0.25, 0.5, 1.0):
        sub = set(order[:int(round(frac * len(order)))])
        rr = {cl: [] for cl in ('c1', 'c2', 'c3')}
        for f in range(5):
            tr = {m for m in sub if fold[m] != f}
            te = {m for m in q if fold[m] == f}
            X, y, g, _ = PT.matrix(rec, Y, cols, feats, tr, ('c1', 'c2', 'c3'), 'd')
            gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
            bs = []
            for seed in (0, 1, 2, 3):
                p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
                bs.append(lgb.train(p, lgb.Dataset(X, label=y, group=gs, feature_name=feats), num_boost_round=int(RK['rounds'])))
            pos = {c: i for i, c in enumerate(cols)}
            for k, r in rec.items():
                if k[0] not in te or not Y[k].any():
                    continue
                Xk = np.ascontiguousarray(r['M'][:, [pos[c] for c in feats]], dtype=np.float32)
                sc = np.mean([b.predict(Xk, num_threads=nth) for b in bs], 0)
                rank = int((sc > sc[Y[k].astype(bool)].max()).sum()) + 1
                rr[k[1]].append(1.0 / rank if rank <= 25 else 0.0)
            print(f'  heldout frac {frac} fold {f} done', flush=True)
        out[str(frac)] = {cl: dict(n=len(v), mrr=round(float(np.mean(v)), 4)) for cl, v in rr.items()}
        print('heldout', frac, json.dumps(out[str(frac)]), flush=True)
    return dict(heldout_5fold=out)


if __name__ == '__main__':
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    ap = argparse.ArgumentParser(); ap.add_argument('--what', required=True); a = ap.parse_args()
    p = os.path.join(EV, 'extra.json')
    res = json.load(open(p)) if os.path.exists(p) else {}
    for w in a.what.split(','):
        res.update({'views': views, 'pep': pep, 'miss': miss, 'heldout': heldout}[w]())
        json.dump(res, open(p, 'w'), indent=1, ensure_ascii=False)
