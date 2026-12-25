"""PROP-106 段 1 (`p106-s1-rule`): 組 s の ranker nodv (δ′4 の型、141 列・500 round・booster seed 0-3) を学ぶ。

学び方は p103_s3_nodv.stage_train と同じ (params・ラベル labels_own.pkl・全 query・derivation__ の 19 列を除く)。行だけが組 s のもの:
  s11 = p103/s2/p2/rows_fn_s11 (identity だけ: 学び直した点が p103/s3/nodv/rankers/p2nodv_s11.pkl と mb116 で一致 < 1e-9、保存しない)
  s12 = p103/s2/p2/rows_fn_s12 (D 測る版 own_d_s12)
  s13・s14 = data/processed/p106/rows_fn_s<s> (D 測る版 p103/s2/dft_v1/own_d_s<s>、p106_s1_chain.sh が作る)
出力: data/processed/p106/rankers/nodv_s<s>.pkl、evidence experiments/evidence/p106-s1/train_s<s>.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p106_s1_train.py --seed 12
"""
import argparse, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s2_p2rk as P2K  # noqa: E402

F, MAIN, ENS4 = P2K.F, P2K.MAIN, P2K.ENS4
P2, QV1 = P2K.P2, P2K.QV1
OUT = os.path.join(MAIN, 'processed/p106')
EV = os.path.join(ROOT, 'experiments/evidence/p106-s1')
REF = os.path.join(MAIN, 'processed/p103/s3/nodv/rankers/p2nodv_s11.pkl')


def rows_root(s):
    if s in (11, 12):
        return os.path.join(P2, f'rows_fn_s{s}', 'jh_own3d_fix')
    return os.path.join(OUT, f'rows_fn_s{s}', 'jh_own3d_fix')


def main(s):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    import p100_train as PT
    ref = pickle.load(open(REF, 'rb'))
    base = pickle.load(open(os.path.join(P2, 'rankers', 'p2s11.pkl'), 'rb'))
    feats, keep = list(base['features']), list(ref['features'])
    params, rounds = dict(ref['params']), int(ref['rounds'])
    assert len(keep) == 141 and rounds == 500 and not any(f.startswith('derivation') for f in keep)
    assert dict(base['params']) == params
    Q = pd.read_parquet(QV1)
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    mids = set(Q.molecule_id)
    Y, _ = pickle.load(open(os.path.join(P2, 'labels_own.pkl'), 'rb'))
    rdir = os.path.join(rows_root(s), 'rows/rows')
    rec, met = F._rows(rdir)
    assert set(Y) == set(rec), '行の query の集合がラベルと違う'
    for m in met:
        assert m['dcol']['own_d'].endswith(f'own_d_s{s}/dft_ema.pt') and m['p102_fragnet_tables'] == 'jh', m['dcol']
    cols = F._cols_own(met[0]['cols'])
    X, y, g, k = PT.matrix(rec, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
    gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
    assert np.isfinite(X).all()
    ki = [feats.index(f) for f in keep]
    Xk = np.ascontiguousarray(X[:, ki])
    assert np.abs(Xk).sum() > 0
    bs, t0 = [], time.time()
    for seed in (0, 1, 2, 3):
        p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        ds = lgb.Dataset(Xk, label=y, group=gs, feature_name=keep, free_raw_data=False)
        bs.append(lgb.train(p, ds, num_boost_round=rounds).model_to_string())
    sec = time.time() - t0
    E, ecols = F._eval(os.path.join(rows_root(s), 'eval/mb116'))
    epos = {c: i for i, c in enumerate(F._cols_own(ecols))}
    Me = np.concatenate([E[m]['M'] for m in sorted(E)])
    Xe = np.ascontiguousarray(Me[:, [epos[f] for f in keep]], dtype=np.float32)

    def pr(bb):
        return np.mean([lgb.Booster(model_str=x).predict(Xe, num_threads=params['num_threads']) for x in bb], 0)
    out = dict(rule='p106-s1-rule', seed_set=s, rows=os.path.relpath(rdir, MAIN), n_rows=int(len(y)), n_groups=len(k), train_sec=round(sec))
    if s == 11:
        d = float(np.abs(pr(bs) - pr(ref['boosters'])).max())
        out['identity_vs_p2nodv_s11_maxdiff_mb116'] = d
        print(f'[p106 s1 train] identity s11 maxdiff {d:.3g}', flush=True)
        assert d < 1e-9, f'学び直しの経路が p2nodv_s11 を再現しない {d}'
    else:
        gn = np.mean([lgb.Booster(model_str=x).feature_importance('gain') for x in bs], 0); gn = gn / gn.sum()
        dd = pr(bs) - pr(ref['boosters'])
        out.update(gain_ens4={f: round(float(gn[keep.index(f)]), 4) for f in ENS4},
                   gain_top5=[(keep[i], round(float(gn[i]), 4)) for i in np.argsort(-gn)[:5]],
                   score_absdiff_vs_s11_mb116=dict(mean=float(np.abs(dd).mean()), max=float(np.abs(dd).max())))
        assert out['score_absdiff_vs_s11_mb116']['max'] > 0, '点が s11 と同じ (配線)'
        os.makedirs(os.path.join(OUT, 'rankers'), exist_ok=True)
        pickle.dump(dict(features=keep, params=params, rounds=rounds, boosters=bs, rows=out['rows'], seed_set=s),
                    open(os.path.join(OUT, 'rankers', f'nodv_s{s}.pkl'), 'wb'))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, f'train_s{s}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p106 s1 train]', json.dumps(out, ensure_ascii=False, default=float)[:600], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True, choices=[11, 12, 13, 14, 15, 16])
    main(ap.parse_args().seed)
