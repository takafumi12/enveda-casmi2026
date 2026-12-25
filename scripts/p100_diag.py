"""PROP-100 記述 (線に入れない): 過信の計器と、ranker_v4b を自前の行に当てた class 別 MRR (.venv、CPU)。

(1) FP の view 単独の正解の窓の順位 (候補の窓の中での順位、rank_norm の特徴から復元、MRR = mean 1/順位、正例のある group / 分子だけ):
    行 (c2 = 正解の参照なし) と読む panel (MB116、正解は train の外) で、full1 (bank の fz_rank)・A・B・D (model_views) / own は Q (bank)・Q s7・Q s17・D。
    行で高く読む panel で低い = その view は行の query を学習内に持つ (学習内の特徴で学んだ ranker はその view を信じすぎる)
(2) ranker_v4b と repro・own_d を自前の行に当てた class 別の group の MRR (正例の最上位の順位、上位 25 で切る)。own_d・repro は学習内 (参考)
出力: experiments/evidence/p100-g0/diag.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_diag.py
"""
import glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')
AS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
VIEWS = {'bank': 'fz_rank', 'A': 'model_views__fzA_rank', 'B': 'model_views__fzB_rank', 'D': 'model_views__fzD_rank'}


def first_pos(cols):
    p = {}
    for i, c in enumerate(cols):
        p.setdefault(c, i)
    return p


def view_mrr(items, cols):
    pos = first_pos(cols)
    out = {}
    for v, c in VIEWS.items():
        rr = []
        for M, y in items:
            if not y.any() or len(y) < 2:
                continue
            r = M[:, pos[c]].astype(np.float64)                 # rank_norm: 0 = 最上位、(n−1) で割った順位
            rank = np.rint(r[y.astype(bool)].min() * (len(y) - 1)) + 1
            rr.append(1.0 / rank)
        out[v] = dict(n=len(rr), mrr=round(float(np.mean(rr)), 4) if rr else None)
    return out


def main():
    import lightgbm as lgb
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    res = {}
    rk = {'v4b': pickle.load(open(os.path.join(AS, 'casmi26-v4b-models/ranker_v4b.pkl'), 'rb'))}
    for a in ('repro', 'own_d'):
        rk[a] = pickle.load(open(os.path.join(OUT, 'rankers', f'{a}.pkl'), 'rb'))
    Bs = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in rk.items()}
    for fp in ('ahmed', 'own'):
        Y, _ = pickle.load(open(os.path.join(OUT, f'labels_{fp}.pkl'), 'rb'))
        rec, cols = {}, None
        for f in sorted(glob.glob(os.path.join(OUT, 'rows', fp, 'rows', 'c*of24.pkl'))):
            d = pickle.load(open(f, 'rb')); rec.update(d['rec']); cols = d['meta']['cols']
        res[f'rows_{fp}'] = {cl: view_mrr([(r['M'], Y[k]) for k, r in rec.items() if k[1] == cl], cols) for cl in ('c1', 'c2')}
        pos = first_pos(cols)
        cm = {}
        for a in (('v4b', 'repro') if fp == 'ahmed' else ('own_d',)):
            feats = rk[a]['features']
            for cl in ('c1', 'c2', 'c3'):
                rr = []
                for k, r in rec.items():
                    if k[1] != cl or not Y[k].any():
                        continue
                    X = np.ascontiguousarray(r['M'][:, [pos[f] for f in feats]], dtype=np.float32)
                    sc = np.mean([b.predict(X, num_threads=nth) for b in Bs[a]], 0)
                    rank = int((sc > sc[Y[k].astype(bool)].max()).sum()) + 1
                    rr.append(1.0 / rank if rank <= 25 else 0.0)
                cm[f'{a}_{cl}'] = dict(n=len(rr), mrr=round(float(np.mean(rr)), 4))
        res[f'rows_{fp}']['ranker_mrr'] = cm
        print(fp, json.dumps(res[f'rows_{fp}']), flush=True)
    T = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels/mb116/truth.parquet'))
    import p100_score as PS  # noqa
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import metric_key
    tk = {str(m): metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
    kc = pickle.load(open(os.path.join(OUT, 'mkey_cache.pkl'), 'rb'))
    for fp in ('ahmed', 'own'):
        rec, cols = PS.load_eval(fp, 'mb116')
        items = []
        for m, r in rec.items():
            y = np.array([(kc.get(s) if s in kc else metric_key(s)) == tk[m] for s in r['smiles']], np.int8)
            items.append((r['M'], y))
        res[f'mb116_{fp}'] = view_mrr(items, cols)
        print('mb116', fp, json.dumps(res[f'mb116_{fp}']), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'diag.json'), 'w'), indent=1)


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    main()
