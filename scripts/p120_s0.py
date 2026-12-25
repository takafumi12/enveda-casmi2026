"""PROP-120 段 0 (`p120-s0`、.venv = rdkit 2026.3.3、CPU): 接続の検査 K1・K2・K3・K7 (数え) を学習の前に行う。panel の点は見ない。

K1 (a) 9 lane の WORK の library (spec_meta・train_structs) の行数と構造 key の集合を e180_400 (p117_feat / p116_r0 が全 lane で使った
       library) と照合 (司令の追記: jnp_c1 だけ違う見込み) (b) a_out (`p118-aout`) の正解の行の key = comp の truth の key (casmi.metric)
       (c) v5 の保存の key (BASE 60・ENG 40・PC 25) = casmi.metric.metric_key(SMILES) の一致率 (H と J-c1np は v5 の保存物が無いので (b) だけ)
K2 H の e1 の作り直しの材料: queries_v1 の行 (p2s11 の rows、Q の z + own D s11 = H ∪ J を抜いた FPNet) が H・h_c1 の各問いの
       窓 (C2a → c2・C2b/none → c3・h_c1 → c1) を持つか、正例の無い群も含むか、候補数、生成物 (pid < 0) の正例
K3 e2 の学習の問い (文献の確認だけ、codebase-map の PROP-069・068 の行) → 分岐 (c) を記録
K7 H・h_c1・各 lane の正解の MassSpecGym (train ∪ val fold = GLACIER/ICEBERG の学習) の在否 (metric key)
出力: experiments/evidence/p120-s0/s0.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_s0.py
"""
import glob, json, multiprocessing as mp, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p114_spec as SP  # noqa: E402
from casmi import metric  # noqa: E402

PR = SP.PR
EV = os.path.join(ROOT, 'experiments/evidence/p120-s0')
NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
LANES9 = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1']
ROWS = os.path.join(PR, 'p103/s2/p2/rows_fn_s11/jh_own3d_fix/rows/rows')
T0 = time.time()


def log(*a):
    print(f'[p120 s0 {time.time()-T0:.0f}s]', *a, flush=True)


def _mk(s):
    try:
        return metric.metric_key(s)
    except Exception:
        return None


def keys_of(smis):
    u = sorted(set(smis))
    with mp.get_context('fork').Pool(NW) as P:
        ks = P.map(_mk, u, chunksize=200)
    return dict(zip(u, ks))


def work_dir(name):
    return os.path.join(SP.spec(name)['kw'], 'work')


def k1_library():
    ref = None; out = {}
    for name in ['e180_400'] + [l for l in LANES9 if l != 'e180_400']:
        w = work_dir(name)
        sm = pd.read_parquet(os.path.join(w, 'spec_meta.parquet'))
        st = pd.read_parquet(os.path.join(w, 'train_structs.parquet'), columns=['key'])
        sk = set(st.key.astype(str))
        o = dict(spec_rows=int(len(sm)), structs=int(len(st)), work=os.path.relpath(w, PR))
        if ref is None:
            ref = (len(sm), sk, sm)
        else:
            o['spec_rows_eq_e180'] = bool(len(sm) == ref[0])
            o['structs_eq_e180'] = bool(sk == ref[1])
            o['structs_only_here'] = len(sk - ref[1]); o['structs_only_e180'] = len(ref[1] - sk)
            if len(sm) == ref[0]:
                cols = [c for c in sm.columns if c in ref[2].columns and sm[c].dtype != object][:6]
                o['spec_meta_numeric_eq'] = bool(all((sm[c].values == ref[2][c].values).all() for c in cols))
        out[name] = o
        log('K1a', name, o)
    return out


def k1_truth_keys():
    out = {}
    for name in LANES9:
        tr = SP.truth(name)
        a = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{name}.parquet'), columns=['molecule_id', 'key', 'y'])
        a['molecule_id'] = a.molecule_id.astype(str)
        pos = a[a.y == 1].groupby('molecule_id').key.agg(lambda s: set(s.astype(str)))
        n_bad = sum(1 for m, ks in pos.items() if tr[m][0] not in ks)
        multi = int((pos.map(len) > 1).sum())
        out[name] = dict(mols_aout=int(a.molecule_id.nunique()), mols_truth=len(tr), mols_with_pos=int(len(pos)),
                         pos_key_ne_truth=int(n_bad), multi_pos=multi, aout_not_in_truth=int(len(set(a.molecule_id) - set(tr))))
        log('K1b', name, out[name])
    # H・h_c1
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    km = keys_of(tr.smiles.astype(str).tolist())
    tk = {m: km[s] for m, s in zip(tr.molecule_id, tr.smiles.astype(str))}
    tk_saved = dict(zip(tr.molecule_id, tr.key.astype(str)))
    for l in ('h', 'h_c1'):
        a = pd.read_parquet(os.path.join(PR, 'p118/a_out', f'{l}.parquet'), columns=['molecule_id', 'key', 'y'])
        a['molecule_id'] = a.molecule_id.astype(str)
        pos = a[a.y == 1].groupby('molecule_id').key.agg(lambda s: set(s.astype(str)))
        out[l] = dict(mols_aout=int(a.molecule_id.nunique()), mols_with_pos=int(len(pos)),
                      pos_key_ne_metric=int(sum(1 for m, ks in pos.items() if tk[m] not in ks)),
                      truth_saved_key_ne_metric=int(sum(1 for m in set(a.molecule_id) if tk_saved.get(m) != tk.get(m))))
        log('K1b', l, out[l])
    return out


def k1_saved_keys():
    """v5 の保存の list の key (chem.score_key、rdkit 2025.3.6) と casmi.metric の key の一致 (上位 25 / 40 / 25)"""
    sys.path.insert(0, HERE)
    import p119_lists as PL
    out = {}
    for name in LANES9:
        D = PL.load_lane(name)
        pairs = []
        for m, b in D['BASE'].items():
            pairs += [('e1', s, k) for s, k in list(zip(b[0], b[1]))[:25]]
        for m, e in D['ENG'].items():
            pairs += [('e2', s, k) for s, k in zip((e or {}).get('smiles') or [], (e or {}).get('keys') or [])]
        for m, p in D['PC'].items():
            pairs += [('pc', s, k) for s, k in zip((p or {}).get('pc') or [], (p or {}).get('pc_keys') or [])]
        km = keys_of([s for _, s, _ in pairs])
        o = {}
        for src in ('e1', 'e2', 'pc'):
            ps = [(s, k) for t, s, k in pairs if t == src]
            ne = [(s, k) for s, k in ps if km[s] is not None and km[s] != k]
            o[src] = dict(n=len(ps), ne=len(ne), none=sum(1 for s, _ in ps if km[s] is None))
        out[name] = o
        log('K1c', name, o)
    return out


def k2_rows():
    sys.path.insert(0, HERE)
    import p117_score as S
    Q, _ = S.h_queries()
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); QV['molecule_id'] = QV.molecule_id.astype(str)
    qv = QV.set_index('molecule_id')
    rec = {}
    for f in sorted(glob.glob(os.path.join(ROWS, 'c*of*.pkl'))):
        d = pickle.load(open(f, 'rb'))
        for k, r in d['rec'].items():
            rec[k] = (len(r['key']), np.asarray(r['pid']), list(r['smiles']))
    Y, _ = pickle.load(open(os.path.join(PR, 'p103/s2/p2/labels_own.pkl'), 'rb'))
    log('K2 rows', len(rec))
    rows = []
    for q in Q.itertuples():
        cls = 'c1' if q.lane == 'h_c1' else ('c2' if q.layer == 'C2a' else 'c3')
        k = (q.molecule_id, cls)
        has = k in rec
        n, pid = (rec[k][0], rec[k][1]) if has else (0, None)
        y = Y.get(k) if has else None
        npos = int(np.asarray(y).sum()) if y is not None else 0
        gen_pos = int((np.asarray(y).astype(bool) & (pid < 0)).sum()) if y is not None else 0
        rows.append(dict(lane=q.lane, molecule_id=q.molecule_id, layer=q.layer, use=bool(q.use), cls=cls, has=has, n=n, npos=npos,
                         gen_pos=gen_pos, drop=str(qv['drop'].get(q.molecule_id, 'NA'))))
    R = pd.DataFrame(rows)
    os.makedirs(EV, exist_ok=True)
    out = dict(n_rec=len(rec), n_rec_groups_with_pos=int(sum(1 for v in Y.values() if np.asarray(v).any())))
    for (l, ly), g in R.groupby(['lane', 'layer']):
        out[f'{l}:{ly}'] = dict(n=int(len(g)), use=int(g.use.sum()), has_group=int(g.has.sum()), drop_nonempty=int((g['drop'] != '').sum()),
                                with_pos=int((g.npos > 0).sum()), gen_pos_only=int(((g.npos > 0) & (g.gen_pos == g.npos)).sum()),
                                n_cand_med=float(g[g.has].n.median()) if g.has.any() else None)
    log('K2', out)
    return out


def k7_msg():
    sys.path.insert(0, HERE)
    import p117_score as S
    # MassSpecGym の全体 (data/external/massspecgym/MassSpecGym.tsv、231k spectra)。p067/msg.parquet は一部 (119k) なので使わない
    m = pd.read_csv(os.path.join(os.path.dirname(PR), 'external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    km0 = keys_of(m.smiles.astype(str).tolist())
    m['key'] = m.smiles.astype(str).map(km0)
    tv = set(m[m.fold.isin(['train', 'val'])].key.dropna().astype(str)); te = set(m[m.fold == 'test'].key.dropna().astype(str))
    out = dict(src='MassSpecGym.tsv (全 231k spectra)、key = casmi.metric.metric_key(smiles)', msg_trainval_keys=len(tv), msg_test_keys=len(te))
    Q, _ = S.h_queries()
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    km = keys_of(tr.smiles.astype(str).tolist())
    tk = {mm: km[s] for mm, s in zip(tr.molecule_id, tr.smiles.astype(str))}
    Q['k'] = Q.molecule_id.map(tk)
    for (l, ly), g in Q.groupby(['lane', 'layer']):
        out[f'{l}:{ly}'] = dict(n=int(len(g)), in_trainval=int(g.k.isin(tv).sum()), in_test_only=int((g.k.isin(te) & ~g.k.isin(tv)).sum()))
    for name in LANES9:
        tr9 = SP.truth(name)
        ks = [v[0] for v in tr9.values()]
        out[name] = dict(n=len(ks), in_trainval=int(sum(k in tv for k in ks)), in_test_only=int(sum((k in te) and (k not in tv) for k in ks)))
    log('K7', out)
    return out


K3 = dict(
    finding='e2 (engine 2) の ranker 2 本は train の spectrum で学習済みで、rank_train.npz に構造の key が無く (G は連番) H・J の群を外せない'
            ' (docs/reference/codebase-map.md の PROP-069 の行・PROP-068 の行「engine 2 の ranker 2 本と engine 1 の full1 は J-np を学習済み」、'
            'PROP-116 B1: 学習内の jnp_c1 で 218/250 を 1 位)。H の正解は全部 train の構造 → H の上の e2 は自己同定に近い漏れ',
    branch='c',
    rule='論点 5 の (c): e2 の順位と「e1 と e2 の 1 位の一致」の列を C から外す (β_allow の経路の点は e1 と PC だけ)。(a) は学習に入るので不可、'
         '(b) は key が無く H・J を抜いて学び直せない (ranker の学習の再現も作者の設計の選択も残る)',
)


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    if sys.argv[1:] == ['--only-k7']:          # K7 だけ作り直す (初回は p067 の一部の MSG を使っていた)
        fn = os.path.join(EV, 's0.json'); out = json.load(open(fn))
        out['K7_msg'] = k7_msg()
        json.dump(out, open(fn, 'w'), ensure_ascii=False, indent=1, default=float)
        return
    out = dict(K3=K3)
    out['K1a_library'] = k1_library()
    out['K1b_truth_keys'] = k1_truth_keys()
    out['K1c_saved_keys'] = k1_saved_keys()
    out['K2_rows'] = k2_rows()
    out['K7_msg'] = k7_msg()
    json.dump(out, open(os.path.join(EV, 's0.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    log('done', os.path.join(EV, 's0.json'))


if __name__ == '__main__':
    main()
