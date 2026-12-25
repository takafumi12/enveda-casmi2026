"""PROP-120 段 0b (`p120-s0b`、K2 の実行・K5・H2 (b)、.venv・CPU): H の全問いの e1 の点を兄弟の塊 5 割りで作り直す (論点 4、設計レビュー B1)。

経路 = v5 の e1 ranker (9c0840a8) の学習だけの経路 (`p112_train9c.build` と同じ: 今の行 + MM2-B の B 行を ppm で揃えて重み 0.15・
params / 500 round は δ′ の rk_meta・seed 0-3)。割り k では **H の割り k の問いの構造 (h・h_c1 の molecule_id) の群を c1・c2・c3 とも
学習から抜く**。割りは H′ の OOF と同じ (p118 の fold_Q = 兄弟の塊 cid の crc32 % 5)。
予測 = 割り k の H の問いの窓 (h_c1 → c1・C2a → c2・C2b / none → c3) の全候補 (正例の無い群も)。点 = 4 本の raw の平均 (SC.predict)。
窓の上位 60 = `p100_score.order_list` (rows の key で重複除去 + 0.15·知名度、知名度は NB と同じ casmi26-pubchem-popularity-prior)。
前検査: capture (mb32) の score と BASE を order_list で再現する (知名度と order_list の版の identity)。
出力: data/processed/p120/e1h/e1h.pkl (git 外、問いごとの窓・raw の点・上位 60)、experiments/evidence/p120-s0b/e1h.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_e1h.py [--folds 0,1,2,3,4] [--smoke]
"""
import argparse, json, os, pickle, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402
import p111_ppm as PP  # noqa: E402
import p100_score as PS  # noqa: E402

PR = os.path.join(SC.MAIN, 'processed')
OUT = os.path.join(PR, 'p120/e1h')
EV = os.path.join(ROOT, 'experiments/evidence/p120-s0b')
W, SEEDS = 0.15, (0, 1, 2, 3)
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))
T0 = time.time()


def log(*a):
    print(f'[p120 e1h {time.time()-T0:.0f}s]', *a, flush=True)


def cls_of(lane, layer):
    return 'c1' if lane == 'h_c1' else ('c2' if layer == 'C2a' else 'c3')


def precheck(pop):
    """capture (mb32・e180_400) の raw score から order_list で BASE を作り直し、保存の BASE と一致するか"""
    out = {}
    for lane in ('mb32', 'e180_400'):
        d = pickle.load(open(os.path.join(PR, 'p112/e1/dprime', lane, 'kroot/kaggle/working/p111_feats.pkl'), 'rb'))
        n = ne_s = ne_v = 0; mx = 0.0
        for m, r in d['mol'].items():
            idx, scs, _ = PS.order_list(np.asarray(r['score'], np.float64), dict(key=r['key'], formula=r['formula'], pid=np.asarray(r['pid'])), pop)
            b = d['BASE'][m]
            smis = [r['smiles'][i] for i in idx]
            n += 1; ne_s += int(smis != list(b['smis']))
            if len(scs) == len(b['scs']):
                mx = max(mx, float(np.max(np.abs(np.asarray(scs) - np.asarray(b['scs'])))) if scs else 0.0)
            else:
                ne_v += 1
        out[lane] = dict(n_mol=n, smis_ne=ne_s, len_ne=ne_v, scs_max_abs=mx)
        log('precheck', lane, out[lane])
    assert all(v['smis_ne'] == 0 and v['len_ne'] == 0 and v['scs_max_abs'] < 1e-6 for v in out.values()), ('order_list の identity', out)
    return out


def load_all():
    import p103_s2_p2rk as P2K
    import p117_score as S
    Q, _ = S.h_queries()
    Q = Q.copy(); Q['fold'] = Q.cid.map(lambda c: zlib.crc32(c.encode()) % 5).values
    assert Q.groupby('molecule_id').fold.nunique().max() == 1
    Y, _ = pickle.load(open(os.path.join(P2K.P2, 'labels_own.pkl'), 'rb'))
    rec, met = P2K.F._rows(os.path.join(P2K.rows_dir('p2s11'), 'rows/rows'))
    cols = P2K.F._cols_own(met[0]['cols'])
    return Q, Y, rec, cols


def train_fold(feats, params, rounds, X, y, g, keys, drop_mids, rec_b):
    gs_all = TR.gsizes(g); st = np.r_[0, np.cumsum(gs_all)]
    keepg = np.array([k[0] not in drop_mids for k in keys])
    keepr = np.repeat(keepg, gs_all)
    Xc, yc, gs = X[keepr], y[keepr], gs_all[keepg]
    jp, jr = feats.index('mass_ppm'), feats.index('mass_ppm_rank')
    stc = np.r_[0, np.cumsum(gs)]
    cur = np.array([float(Xc[stc[i] + np.flatnonzero(yc[stc[i]:stc[i + 1]] > 0)[0], jp]) for i in range(len(gs))])
    Bi = rec_b
    nB, nC = len(Bi), len(gs)
    bppm = PP.true_ppm_rows([r['M'] for _, r in Bi], [r['y'] for _, r in Bi], jp)
    bmap = PP.qmap(bppm, bppm, cur)
    MB = [PP.shift_window(r['M'], jp, jr, np.float32(bmap[i] - bppm[i])) for i, (_, r) in enumerate(Bi)]
    c = W * nC / nB
    Xt = np.ascontiguousarray(np.concatenate([Xc] + MB), dtype=np.float32)
    yt = np.concatenate([yc.astype(np.float32)] + [r['y'].astype(np.float32) for _, r in Bi])
    gt = np.concatenate([gs, np.array([len(r['y']) for _, r in Bi])])
    wt = np.concatenate([np.ones(len(yc), np.float32), np.full(len(yt) - len(yc), c, np.float32)])
    t0 = time.time()
    _, bs = TR.fit(Xt, yt, gt, feats, params, rounds, SEEDS, w=wt)
    return bs, dict(n_cur=int(nC), n_cur_drop=int((~keepg).sum()), n_B=int(nB), c=round(c, 6), secs=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--smoke', action='store_true', help='割り 0・seed 1 本・50 round で配線だけ確かめる (出力は _smoke)')
    a = ap.parse_args()
    pop = SC.pop_v1()
    pre = precheck(pop)
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=NTH)
    global SEEDS
    if a.smoke:
        SEEDS = (0,); rounds = 50
    X, y, g, keys = TR.cur_rows(feats)
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None]
    Q, Y, rec, cols = load_all()
    log('Q', len(Q), Q.groupby(['lane', 'layer']).size().to_dict(), 'rec', len(rec))
    folds = [int(x) for x in a.folds.split(',')]
    if a.smoke:
        folds = folds[:1]
    res, meta = {}, {}
    for k in folds:
        qk = Q[Q.fold == k]
        drop = set(qk.molecule_id)
        bs, mt = train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
        rk = (feats, bs)
        nhas = 0
        for q in qk.itertuples():
            cl = cls_of(q.lane, q.layer)
            kk = (q.molecule_id, cl)
            r = rec.get(kk)
            o = dict(lane=q.lane, molecule_id=q.molecule_id, layer=q.layer, use=bool(q.use), cls=cl, fold=k, has=r is not None)
            if r is not None and len(r['key']):
                sc = SC.predict(r['M'], cols, rk).astype(np.float64)
                pid = np.asarray(r['pid'])
                idx, scs, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=pid), pop)
                yy = np.asarray(Y[kk]).astype(bool) if kk in Y else np.zeros(len(pid), bool)
                o.update(pid=pid, key=list(r['key']), smiles=list(r['smiles']), score=sc.astype(np.float32), y=yy,
                         top_idx=np.asarray(idx, np.int32), top_f=np.asarray(scs, np.float32))
                nhas += 1
            res[(q.lane, q.molecule_id)] = o
        mt['n_q'] = int(len(qk)); mt['n_has'] = nhas
        meta[k] = mt
        log('fold', k, mt)
    os.makedirs(OUT, exist_ok=True)
    suf = '_smoke' if a.smoke else ''
    pickle.dump(dict(res=res, meta=meta, feats=feats, seeds=list(SEEDS), rounds=rounds), open(os.path.join(OUT, f'e1h{suf}.pkl'), 'wb'), protocol=4)
    # K5・H2 (b) (Y の印で。metric key での確認は特徴の器で行う)
    R = []
    for (l, m), o in res.items():
        d = dict(lane=l, layer=o['layer'], use=o['use'], has=o['has'] and 'pid' in o)
        if d['has']:
            yy, pid, ti = o['y'], o['pid'], o['top_idx']
            top = np.zeros(len(pid), bool); top[ti] = True
            d.update(pos_win=bool(yy.any()), pos_top=bool((yy & top).any()), pos_top_pool=bool((yy & top & (pid >= 0)).any()),
                     pos_top_gen=bool((yy & top & (pid < 0)).any()), n_top=int(top.sum()),
                     rank1_pos=bool(yy[ti[0]]) if len(ti) else False)
        R.append(d)
    R = pd.DataFrame(R)
    k5 = {}
    for (l, ly), gq in R.groupby(['lane', 'layer']):
        gh = gq[gq.has]
        k5[f'{l}:{ly}'] = dict(n=int(len(gq)), use=int(gq.use.sum()), has=int(len(gh)),
                               **({} if not len(gh) else dict(pos_win=int(gh.pos_win.sum()), pos_top=int(gh.pos_top.sum()), pos_top_pool=int(gh.pos_top_pool.sum()),
                                                            pos_top_gen=int(gh.pos_top_gen.sum()), rank1_pos=int(gh.rank1_pos.sum()), n_top_med=float(gh.n_top.median()))))
    h2b = int(R[(R.layer == 'C2b') & R.has].pos_top_pool.sum()) if 'pos_top_pool' in R else None
    out = dict(precheck=pre, folds=meta, K5=k5, H2b_C2b_pool_pos_in_top60=h2b, smoke=a.smoke, seeds=list(SEEDS), rounds=rounds,
               out=os.path.relpath(os.path.join(OUT, f'e1h{suf}.pkl'), PR))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, f'e1h{suf}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('K5', json.dumps(k5, ensure_ascii=False)); log('H2b', h2b)
    assert h2b == 0, ('H2 (b): C2b 型の正解の pool の行に e1 の上位 60 の点が付く', h2b)


if __name__ == '__main__':
    main()
