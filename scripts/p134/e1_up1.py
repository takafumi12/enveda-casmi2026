"""PROP-134 段 3 (a): up1 の e1 の窓の点 (e1_raw・e1_rank・e1_gap) を δ の表の行に付ける (.venv、CPU)。守りの e1top (e1_rank == 1) と θ の材料。

e1 の窓 = **δ の表の候補 (A_a_inB の行) だけ** (定義の替え、要記録)。旧 (p120_feat の e1_long) の窓は e1 自身の候補の窓 (v5 の capture・p103 の rows) の
上位 60 で、表の行と mkey で突き合わせた (旧の mb32 で 24% の行に点、全分子に e1top)。up1 の上流で e1 の窓を作り直す器は無く (capture は v5 の NB の
上流)、注入 (scripts/p134/hinj.py) が表の候補に 9c′ の入力の 141 列 (rk_feats) を up1 の部品で付けているので、その M に ranker を当てる。
並べは旧と同じ `p100_score.order_list` (rec の key で重複除去・上位 60・z + 0.15·知名度、pid < 0 は知名度なし) → (molecule_id, mkey) の先を残す
→ 表の行に mkey で付ける。e1_gap = e1_raw − 分子の上位 60 の e1_raw の最大。

  --stage lanes : ev1・mm2a_0〜2・mb32・e180_400・e180_rest1172 = 9c′ (p112/own_9c、p120_feat の 9 lane と同じ ranker) をそのまま当てる
                  (9c′ の学習の key と EV1・守りの key は K2 で 0)
  --stage h     : h・h_c1 = p120_e1h の型の OOF (9c′ の経路を H の割り k の問いの構造を抜いて学び直す、4 seed・rk_meta の round、割り = crc32(cid) % 5)。
                  identity: 学び直した割りの ranker を旧の窓 (p103 の rows) に当てて p120/e1h/e1h.pkl の score と比べる (記録、max |Δ|)
  --stage wlanes|wh : 案 (i) (司令の判断 11-08、本線)。窓 = engine 1 自身の窓 (scripts/p134/hinj.py --mode identity = pool の窓 + 生成、
                  up1 の部品・除き、p134/hfeat/<set>_up1_e1w) に lanes / h と同じ点を当て、上位 60 を SMILES の metric key で表の行へ
                  (旧 p120_feat.e1_long と同じ)。出力は <lane>_w.parquet・e1_up1_w{lanes,h}.json。--wtag smoke は smoke の窓
出力: data/processed/p134/e1_up1/<lane>.parquet (git 外、δ の表 p134/feat/<lane> と同じ行の順: molecule_id・key・e1_raw・e1_rank・e1_gap)
      experiments/evidence/p134-base/e1_up1_<stage>.json (lane ごとの点の付く行・e1top の在る分子・e1top の e1_raw の分位・旧 (p128/feat) の e1top と mkey が同じ分子の割合)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/e1_up1.py --stage lanes|h [--lanes ...] [--smoke]
"""
import argparse, hashlib, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p134')
OUT = os.path.join(P, 'e1_up1')
EV = os.path.join(ROOT, 'experiments/evidence/p134-base')
GLANES = ['ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
OLD = {'e180_rest1172': ['rest_0', 'rest_1', 'rest_2']}          # 旧 (p128/feat) の組
T0 = time.time()


def log(*a):
    print(f'[p134 e1 {time.time()-T0:.0f}s]', *a, flush=True)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def recs(l, sub='_up1'):
    """注入の rec → {問い: (ok, key, pid, M)}、cols。sub='_up1_e1w' = engine 1 自身の窓 (hinj.py --mode identity、ok は None)"""
    import glob
    s = 'h' if l in ('h', 'h_c1') else l
    fs = sorted(glob.glob(os.path.join(P, 'hfeat', f'{s}{sub}', 'c*of*.pkl')))
    assert fs, (s, '注入の出力が無い')
    out, cols = {}, None
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        assert d['meta']['parts'].get('name') == 'up1', f
        cols = cols or d['meta']['cols']
        assert d['meta']['cols'] == cols
        for q, r in d['rec'].items():
            if s == 'h':
                ln, q = q.split(':', 1)
                if ln != l:
                    continue
            pid = np.asarray(r['pid'])
            assert len(pid) == r['M'].shape[0] == len(r['key']), (l, q)
            out[q] = (None if r['ok'] is None else np.asarray(r['ok'], bool), list(r['key']), pid, r['M'], list(r['smiles']))
    return out, cols


def window(T, R, cols, score_fn, pop):
    """表 T (p134/feat/<lane>) の行に e1 の点を付ける。score_fn(q, M) → 点 (None = 点なし)"""
    from p100_score import order_list
    rows = []
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        if m not in R:
            continue
        ok, ks, pid, M, _ = R[m]
        assert len(ok) == len(ii) and int(ok.sum()) == len(ks)
        s = score_fn(m, M)
        if s is None or not len(ks):
            continue
        s = np.asarray(s, np.float64)
        idx, _, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        jj = ii[ok]
        for i, j in enumerate(idx):
            rows.append((m, T.mkey.values[jj[j]], float(s[j]), i + 1))
    E = pd.DataFrame(rows, columns=['molecule_id', 'mkey', 'e1_raw', 'e1_rank'])
    E = E.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    E['e1_gap'] = E.e1_raw - E.groupby('molecule_id').e1_raw.transform('max')
    O = T[['molecule_id', 'key', 'mkey']].merge(E, on=['molecule_id', 'mkey'], how='left')
    assert len(O) == len(T) and (O.key.values == T.key.values).all()
    return O.drop(columns='mkey')


def window_w(T, R, cols, score_fn, pop):
    """案 (i): e1 の窓 = engine 1 自身の窓 (pool の窓 + 生成、hinj --mode identity)。旧 (p120_feat.e1_long) と同じく
    order_list の上位 60 を SMILES の metric key (p120_feat.mkeys) で δ の表の行 (mkey) に付ける"""
    from p100_score import order_list
    from p120_feat import mkeys
    want = set(T.molecule_id.unique())
    rows = []
    for m, (ok, ks, pid, M, smi) in R.items():
        if m not in want or not len(ks):
            continue
        s = score_fn(m, M)
        if s is None:
            continue
        s = np.asarray(s, np.float64)
        idx, _, _ = order_list(s, dict(key=ks, formula=[''] * len(ks), pid=pid), pop)
        for i, j in enumerate(idx):
            rows.append((m, smi[j], float(s[j]), i + 1))
    E = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'e1_raw', 'e1_rank'])
    E['mkey'] = pd.Series(mkeys(E.smiles.tolist()) if len(E) else [], dtype=object)
    E = E.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first').drop(columns='smiles')
    E['mkey'] = E.mkey.astype(object); E['molecule_id'] = E.molecule_id.astype(object)
    E['e1_gap'] = E.e1_raw - E.groupby('molecule_id').e1_raw.transform('max')
    O = T[['molecule_id', 'key', 'mkey']].merge(E, on=['molecule_id', 'mkey'], how='left')
    assert len(O) == len(T) and (O.key.values == T.key.values).all()
    return O.drop(columns='mkey'), dict(win_mols=int(E.molecule_id.nunique()), win_rows_top60=int(len(E)),
                                        win_rows_on_table=int(O.e1_raw.notna().sum()))


def summary(l, T, O):
    top = O.e1_rank == 1
    nm = T.molecule_id.nunique()
    st = dict(rows=int(len(O)), mols=int(nm), frac_rows_e1=float(O.e1_raw.notna().mean()),
              mols_e1top=int(O[top].molecule_id.nunique()),
              e1top_raw_q10_50_90=[float(x) for x in np.nanquantile(O.e1_raw[top], [0.1, 0.5, 0.9])] if top.any() else None)
    y = T.y.astype(bool).values
    tm = O[top & y].molecule_id.nunique()
    st['e1top_is_truth_mols'] = int(tm)
    olds = [o for o in OLD.get(l, [l])]
    ofs = [os.path.join(PR, 'p128/feat', f'{o}.parquet') for o in olds]
    if all(os.path.exists(f) for f in ofs):
        X = pd.concat([pd.read_parquet(f, columns=['molecule_id', 'mkey', 'e1_raw', 'e1_rank', 'y']) for f in ofs], ignore_index=True)
        X['molecule_id'] = X.molecule_id.astype(str)
        ot = X[X.e1_rank == 1].drop_duplicates('molecule_id').set_index('molecule_id')
        nt = O.assign(mkey=T.mkey.values)[top].drop_duplicates('molecule_id').set_index('molecule_id')
        com = ot.index.intersection(nt.index)
        st['old'] = dict(frac_rows_e1=float(X.e1_raw.notna().mean()), mols=int(X.molecule_id.nunique()), mols_e1top=int(len(ot)),
                         e1top_raw_q10_50_90=[float(x) for x in np.nanquantile(ot.e1_raw, [0.1, 0.5, 0.9])] if len(ot) else None,
                         e1top_is_truth_mols=int(X[(X.e1_rank == 1) & X.y.astype(bool)].molecule_id.nunique()),
                         common_mols=int(len(com)), same_e1top_mkey=int((ot.loc[com, 'mkey'] == nt.loc[com, 'mkey']).sum()))
    log(l, json.dumps(st, ensure_ascii=False))
    return st


def feat(l, smoke):
    T = pd.read_parquet(os.path.join(P, 'feat', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y'])
    T['molecule_id'] = T.molecule_id.astype(str)
    if smoke:
        keep = sorted(T.molecule_id.unique())[:20]
        T = T[T.molecule_id.isin(keep)].reset_index(drop=True)
    return T


def save(l, O, smoke):
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f'{l}{"_smoke" if smoke else ""}.parquet')
    assert smoke or not os.path.exists(out), f'{out} が既にある'
    O.to_parquet(out, index=False)


def stage_lanes(lanes, smoke, w=False, tag=''):
    import p111_score as SC
    import p114_spec as SP
    rk = SC.ranker(SP.RANKER_9C); pop = SC.pop_v1()
    res = dict(ranker=os.path.relpath(SP.RANKER_9C, PR), ranker_sha=sha(SP.RANKER_9C)[:16], window='e1w' if w else 'delta_rows', sets={})
    for l in lanes:
        T = feat(l, smoke and not w)
        if w:
            R, cols = recs(l, '_up1_e1w' + (('_' + tag) if tag else ''))
            if tag:                                   # smoke の窓は一部の分子だけ
                T = T[T.molecule_id.isin(set(R))].reset_index(drop=True)
            O, ws = window_w(T, R, cols, lambda m, M: SC.predict(M, cols, rk), pop)
            res.setdefault('win', {})[l] = ws
        else:
            R, cols = recs(l)
            O = window(T, R, cols, lambda m, M: SC.predict(M, cols, rk), pop)
        assert O.e1_raw.notna().any(), (l, 'e1 の点が全欠け')
        res['sets'][l] = summary(l, T, O)
        save(l + ('_w' if w else ''), O, smoke or bool(tag))
    return res


def stage_h(smoke, w=False, tag=''):
    import p111_score as SC
    import p111_train as TR
    import p117_score as S
    import p120_e1h as E1
    pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=E1.NTH)
    if smoke:
        E1.SEEDS = (0,); rounds = 50
    X, y, g, keys = TR.cur_rows(feats)
    import p103_s2_p2rk as P2K                                    # 9c′ の学習の問い (h 1,969・j_e180 1,500) が FC1・EV1 に塊の単位で触れない (S4)
    from casmi.roles import assert_sealed_queries
    QV = pd.read_parquet(P2K.QV1); QV = QV[QV['drop'] == '']
    assert {m for m, _ in keys} <= set(QV.molecule_id), '9c′ の学習の行の問いが QV1 に無い'
    assert_sealed_queries(QV.truth_key, '9c′ の学習の問い (e1_up1 の割りの学び直し)', smiles=dict(zip(QV.truth_key, QV.truth_smiles)))
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    rec_b = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None]
    Q, Yold, rec_old, cols_old = E1.load_all()                  # 割りは旧と同じ (p117/feat の h・h_c1 の問い、兄弟の塊)
    fold = dict(zip(Q.lane + ':' + Q.molecule_id, Q.fold))
    old = pickle.load(open(os.path.join(PR, 'p120/e1h/e1h.pkl'), 'rb'))['res'] if not smoke else {}
    tabs = {}
    for l in ('h', 'h_c1'):
        T = feat(l, smoke and not w)
        R, cols = recs(l, ('_up1_e1w' + (('_' + tag) if tag else '')) if w else '_up1')
        if w and tag:
            T = T[T.molecule_id.isin(set(R))].reset_index(drop=True)
        miss = [m for m in R if f'{l}:{m}' not in fold]
        # h_c1 の up1 (R95x 262) は旧の p117/feat/h_c1 (写しを除かない 354) の部分集合の見込み。割りが無い問いは止める
        assert not miss, (l, '割りの無い問い', len(miss), miss[:5])
        tabs[l] = (T, R, cols)
    folds = [0] if smoke else [0, 1, 2, 3, 4]
    models, meta, ident = {}, {}, {}
    for k in folds:
        drop = set(Q.molecule_id[Q.fold == k])
        bs, mt = E1.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
        models[k] = (feats, bs); meta[k] = mt
        # identity: 旧の窓に当てて p120 の score と
        dmax, n = 0.0, 0
        for q in Q[Q.fold == k].itertuples():
            o = old.get((q.lane, q.molecule_id))
            kk = (q.molecule_id, E1.cls_of(q.lane, q.layer))
            r = rec_old.get(kk)
            if o is None or r is None or 'score' not in o or not len(r['key']):
                continue
            sc = SC.predict(r['M'], cols_old, models[k])
            dmax = max(dmax, float(np.max(np.abs(sc - o['score'].astype(np.float64))))); n += 1
        ident[k] = dict(n_q=n, max_abs_score=dmax)
        log('fold', k, mt, ident[k])
    res = dict(seeds=list(E1.SEEDS), rounds=rounds, folds=meta, identity_vs_p120_e1h=ident, sets={})
    for l, (T, R, cols) in tabs.items():
        def fn(m, M, l=l, cols=cols):
            k = fold[f'{l}:{m}']
            return SC.predict(M, cols, models[k]) if k in models else None
        if w:
            O, ws = window_w(T, R, cols, fn, pop)
            res.setdefault('win', {})[l] = ws
        else:
            O = window(T, R, cols, fn, pop)
        assert O.e1_raw.notna().any(), (l, 'e1 の点が全欠け')
        res['sets'][l] = summary(l, T, O)
        save(l + ('_w' if w else ''), O, smoke or bool(tag))
    res['window'] = 'e1w' if w else 'delta_rows'
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['lanes', 'h', 'wlanes', 'wh'])
    ap.add_argument('--wtag', default='', help='wlanes: hinj --mode identity の tag (smoke)')
    ap.add_argument('--lanes', default=','.join(GLANES))
    ap.add_argument('--smoke', action='store_true', help='lane ごとに 20 分子・h は割り 0・seed 1 本・50 round (出力は _smoke)')
    a = ap.parse_args()
    if a.stage in ('lanes', 'wlanes'):
        ls = a.lanes.split(','); assert set(ls) <= set(GLANES), ls
        r = stage_lanes(ls, a.smoke, w=a.stage == 'wlanes', tag=a.wtag)
        if a.wtag:
            a.smoke = True
    else:
        r = stage_h(a.smoke, w=a.stage == 'wh', tag=a.wtag)
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(prop='PROP-134', stage=f'段 3 (a) e1_up1 --stage {a.stage}', smoke=a.smoke, **r),
              open(os.path.join(EV, f'e1_up1_{a.stage}{"_smoke" if a.smoke else ""}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE', a.stage)
