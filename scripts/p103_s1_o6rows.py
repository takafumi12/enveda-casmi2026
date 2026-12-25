"""PROP-103 段 1 O6: engine 2 の 2 本目の ranker (b) の学習行 (megayak `sim_rank_rows_nofp.npz` の代わり) を自前のコードで作る。

megayak の README (data/external/pub420/ds/casmi26-simulated-ranker-rows/README.md) の手順を engine 2 の特徴の関数
(本線の casmi_engine.py の build_index・compute_channels・compute_frag・BLOCKS = base/libx/anapol/fragx、use_fp=False) で再現する:
  - query 集合 7 つ: np (enveda-np-examples) 250・gnps 400・riken 300・mona 300・msdial 300・massbank 300・pluskal_ms2 400 分子
  - 各分子 2 回: S=0 class-1 の模擬 (library から query の library の行を全部除く) / S=1 class-2 の模擬 (library から
    その集合の正解の構造 (metric key) の行を全部除く。構造は pool に残す)
  - 候補 pool = COCONUT (prvsiyan の bank、engine 2 の kroot と同じ) ∪ train の構造、±10 ppm (CFG.PPM_WIN、空なら 30 ppm)
  - 出力の形は megayak と同じ: X (n, 51) float32・Y int8・S int8・G int32 (分子 i の S=0 が 2i、S=1 が 2i+1)・Q int8・blocks・sets
決めたこと (README に書かれていない点、記録):
  - query の spectrum は train のその library の行。1 分子 16 本まで (test の上限、無作為)。np 以外の分子は無作為 (seed)、
    評価 panel (E180_400・MB116) の正解の key は query に選ばない (np は megayak と同じく 250 全部 = jnp_c1 の正解を含む)
  - 正解が候補に無い分子は捨て、集合ごとに無作為の順で N 分子に達するまで足す。正解の判定は casmi.metric の metric_key (label 段)
  - 正解と同じ key の候補が複数あれば最初の 1 行を正、他の同じ key の行は落とす (megayak は group ごとに正が 1)
  - CFG.N_ANALOG = 200 (本線の runner の設定。推論と同じ特徴の分布)
段:
  feat  (.venv_fwd): 1 プロセスで library・pool を 1 回作り、集合ごとに S=0・S=1 の index を作り直して特徴を出す
        → data/processed/p103/o6/rows/seed<k>/feat_<set>.pkl
  label (.venv、rdkit 2026.3.3): 候補の SMILES の metric_key で Y を付け、N 分子に切って npz に
        → data/processed/p103/o6/rows/seed<k>/sim_rank_rows_nofp.npz と evidence p103-s1/o6_rows_seed<k>.json
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_o6rows.py --stage feat --seed 0
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s1_o6rows.py --stage label --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
OUT = os.path.join(MAIN, 'processed/p103/o6/rows')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1')
# engine 2 のソース = base_ag の engine 2 の再走 (e2ag q) が書いたもの (本線 + p085 の注入のパッチ、/kaggle/input は kroot に置換済み)
ENG = os.path.join(MAIN, 'processed/p103/e2ag/q/e2k25/e180_400/eng')
TRAIN = os.path.join(MAIN, 'raw/train.parquet')
GROUPS = os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet')
PANELS = [os.path.join(MAIN, 'processed/p033/panels', p, 'truth.parquet') for p in ('e180_400', 'mb116')]
SETS = (('np', 'enveda-np-examples', 250), ('gnps', 'gnps', 400), ('riken', 'riken', 300), ('mona', 'mona', 300),
        ('msdial', 'msdial', 300), ('massbank', 'massbank', 300), ('pluskal_ms2', 'pluskal_ms2', 400))
BLOCKS = ('base', 'libx', 'anapol', 'fragx')
OVERSAMPLE = 1.25
MAX_SPEC = 16


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def stage_feat(seed: int, limit: int = 0):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    sys.path.insert(0, ENG)
    os.environ['P085_INJ'] = os.path.join(OUT, 'empty_inj.json')
    os.makedirs(OUT, exist_ok=True)
    json.dump({}, open(os.environ['P085_INJ'], 'w'))
    import casmi_engine as E
    import pv_fp
    pv_fp.molecule_logits = lambda *a, **k: None      # ranker (b) は use_fp=False (zlog を使わない)。FPNet は読まない
    E.CFG.N_ANALOG = 200
    coco_dir = os.path.dirname(E.find('coco_fp.npy'))
    E.find = (lambda _f: (lambda n: os.path.join(coco_dir, 'fp_bits.npy') if n == 'fp_bits.npy' else _f(n)))(E.find)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    od = os.path.join(OUT, f'seed{seed}' if not limit else f'smoke{seed}')
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    # --- library (本線の load_library) と行ごとの metric key・library 名
    L = E.load_library(TRAIN)
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'normalized_smiles', 'adduct', 'precursor_mz', 'ionization_mode', 'instrument_type'])
    lib = np.asarray(t.column('ingest_lib').to_pylist(), dtype=object)
    g = pd.read_parquet(GROUPS, columns=['normalized_smiles', 'metric_key'])
    km = dict(zip(g.normalized_smiles, g.metric_key))
    rkey = np.asarray([km.get(s) for s in t.column('normalized_smiles').to_pylist()], dtype=object)
    assert len(lib) == len(L['prec']) == len(rkey) and (rkey != None).mean() > 0.99, 'train の行と metric key の対応'  # noqa: E711
    # --- pool = COCONUT bank ∪ train の構造 (README どおり。BIO・PCL は入れない)
    cm = pickle.load(open(os.path.join(coco_dir, 'coco_meta.pkl'), 'rb'))
    co_fp = np.load(os.path.join(coco_dir, 'coco_fp.npy')); co_mass = np.load(os.path.join(coco_dir, 'coco_mass.npy'))
    co_keys = np.asarray(cm['keys'], dtype=object); co_smi = np.asarray(cm['smiles'], dtype=object)
    tr = pd.DataFrame({'ik': L['ik'], 'smi': L['smi']}).dropna().drop_duplicates('ik')
    tr = tr[~tr.ik.isin(set(co_keys))]
    from multiprocessing import Pool as MPool
    with MPool(workers) as mp:
        res = mp.map(E.fp_and_mass, list(tr.smi), chunksize=500)
    ok = np.array([r is not None for r in res])
    fp = np.vstack([co_fp, np.stack([r[0] for r in res if r is not None])])
    mass = np.concatenate([co_mass, np.array([r[1] for r in res if r is not None])])
    keys = np.concatenate([co_keys, tr.ik.values[ok]]); smis = np.concatenate([co_smi, tr.smi.values[ok]])
    good = np.isfinite(mass)
    o = np.argsort(np.where(good, mass, 1e18), kind='mergesort')[: good.sum()]
    P = dict(fp=fp[o], mass=mass[o], keys=keys[o], smiles=smis[o])
    P['k2i'] = pd.Series(np.arange(len(o)), index=P['keys']); P['k2i'] = P['k2i'][~P['k2i'].index.duplicated()]
    P['n0'] = len(o)
    E.POOL = P
    E._P85['n0'] = len(o)
    row_p0 = P['k2i'].reindex(L['ik']).fillna(-1).values.astype(np.int64)
    E.log(f'[o6] pool {len(o):,} (COCONUT {len(co_keys):,} + train {int(ok.sum()):,}); library rows with pool row {(row_p0 >= 0).mean():.4f}')
    meta = dict(seed=seed, coco_dir=coco_dir, coco_sha={f: _sha(os.path.join(coco_dir, f)) for f in ('coco_fp.npy', 'coco_meta.pkl', 'coco_mass.npy', 'fp_bits.npy')},
                n_pool=int(len(o)), n_coco=int(len(co_keys)), n_train_struct=int(ok.sum()), n_analog=E.CFG.N_ANALOG, sets={})
    excl = set()
    for p in PANELS:
        excl |= set(pd.read_parquet(p).key.astype(str))
    # --- 集合ごと
    for qi, (sname, lname, n_want) in enumerate(SETS):
        if limit:   # smoke: 先頭 2 集合を数分子だけ
            if qi >= 2:
                break
            n_want = limit
        fo = os.path.join(od, f'feat_{sname}.pkl')
        if os.path.exists(fo):
            E.log(f'[o6] {sname} 済み → 飛ばす'); continue
        rng = np.random.default_rng(10300 + 100 * seed + qi)
        inlib = np.where(lib == lname)[0]
        ks = sorted(set(rkey[inlib]) - {None})
        if sname != 'np':
            ks = [k for k in ks if k not in excl]
            ks = list(rng.permutation(np.asarray(ks, dtype=object)))[: int(np.ceil(n_want * OVERSAMPLE))]
        else:
            assert len(ks) == 250, (sname, len(ks))
            if limit:
                ks = ks[:limit]
        kset = set(ks)
        qrows = inlib[np.isin(rkey[inlib], list(kset))]
        df = pd.DataFrame({'row': qrows, 'key': rkey[qrows]})
        df = df.groupby('key', sort=False, group_keys=False).apply(
            lambda d: d if len(d) <= MAX_SPEC else d.sample(MAX_SPEC, random_state=int(rng.integers(1 << 30))))
        qrows = np.sort(df.row.values)
        te = pd.DataFrame({'molecule_id': [f'{sname}|{k}' for k in rkey[qrows]],
                           'ms2_mzs': [L['mz'][L['off'][r]:L['off'][r + 1]] for r in qrows],
                           'ms2_normalized_intensities': [L['it'][L['off'][r]:L['off'][r + 1]] for r in qrows],
                           'precursor_mz': L['prec'][qrows], 'adduct': t.column('adduct').take(qrows).to_pylist(),
                           'ionization_mode': t.column('ionization_mode').take(qrows).to_pylist(),
                           'instrument_type': t.column('instrument_type').take(qrows).to_pylist(),
                           'collision_energy_ev': np.nan})
        drop = {0: lib == lname, 1: np.isin(rkey, list(kset))}
        recs = {}
        for s in (0, 1):
            L['row_p'] = np.where(drop[s], -1, row_p0)
            I = E.build_index(L)
            _, rs = E.compute_channels(L, I, None, te)
            recs[s] = rs
            del I
        r0, r1 = recs[0], recs[1]
        assert [r['mid'] for r in r0] == [r['mid'] for r in r1]
        for a, b in zip(r0, r1):
            assert np.array_equal(a['cand'], b['cand']), ('S=0・S=1 の候補が違う', a['mid'])
        E.compute_frag(r0, workers)
        out = {}
        for a, b in zip(r0, r1):
            b.pop('specs', None)
            if not len(a['cand']):
                continue
            for k in ('frag', 'frag_ad', 'frag_mean', 'frag_pol'):
                b[k] = a[k]
            cfp = E.pool_fps(a['cand'])
            X = [np.hstack([E.BLOCKS[bl](dict(r, zlog=None), cfp) for bl in BLOCKS]).astype(np.float32) for r in (a, b)]
            assert X[0].shape[1] == 51 and np.isfinite(X[0]).all() and np.isfinite(X[1]).all(), a['mid']
            out[a['mid']] = dict(smiles=P['smiles'][a['cand']].tolist(), pkeys=P['keys'][a['cand']].tolist(), X0=X[0], X1=X[1],
                                 lib0=float(a['lib'].max()), lib1=float(b['lib'].max()))
        nz = np.mean([v['X0'].any() for v in out.values()])
        assert len(out) > 0.5 * len(ks) and nz > 0.99, (sname, len(out), len(ks), nz)
        pickle.dump(dict(set=sname, qi=qi, order=[f'{sname}|{k}' for k in ks], feats=out, n_want=n_want, n_spec=int(len(qrows))), open(fo, 'wb'))
        meta['sets'][sname] = dict(n_keys=len(ks), n_spec=int(len(qrows)), n_mol_with_cand=len(out),
                                   n_rows=int(sum(len(v['smiles']) for v in out.values())),
                                   lib_rows_dropped_s0=int(drop[0].sum()), lib_rows_dropped_s1=int(drop[1].sum()))
        E.log(f'[o6] {sname}: {json.dumps(meta["sets"][sname])}')
        json.dump(meta, open(os.path.join(od, f'feat_meta_{sname}.json'), 'w'), indent=1)
    meta['secs'] = round(time.time() - t0)
    json.dump(meta, open(os.path.join(od, 'feat_meta.json'), 'w'), indent=1)
    E.log('[o6] feat DONE')


def stage_label(seed: int, limit: int = 0):
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from multiprocessing import Pool
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    od = os.path.join(OUT, f'seed{seed}' if not limit else f'smoke{seed}')
    Xs, Ys, Ss, Gs, Qs = [], [], [], [], []
    info = dict(seed=seed, sets={})
    gi = 0
    for qi, (sname, _, n_want) in enumerate(SETS):
        if limit:
            if qi >= 2:
                break
            n_want = limit
        d = pickle.load(open(os.path.join(od, f'feat_{sname}.pkl'), 'rb'))
        F = d['feats']
        allsmi = sorted({s for v in F.values() for s in v['smiles']})
        with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as p:
            mk = dict(zip(allsmi, p.map(_mk, allsmi, chunksize=256)))
        n_ok = n_notin = n_dup = n_empty = 0
        for mid in d['order']:
            if n_ok == n_want:
                break
            v = F.get(mid)
            if v is None:
                n_empty += 1; continue
            truth = mid.split('|', 1)[1]
            kk = [mk[s] for s in v['smiles']]
            hit = [i for i, k in enumerate(kk) if k == truth]
            if not hit:
                n_notin += 1; continue
            keep = np.array([i not in hit[1:] for i in range(len(kk))])
            n_dup += len(hit) - 1
            y = np.zeros(len(kk), np.int8); y[hit[0]] = 1; y = y[keep]
            for s, X in ((0, v['X0']), (1, v['X1'])):
                Xs.append(X[keep]); Ys.append(y); Ss.append(np.full(len(y), s, np.int8))
                Gs.append(np.full(len(y), gi + s, np.int32)); Qs.append(np.full(len(y), qi, np.int8))
            gi += 2
            n_ok += 1
        assert n_ok == n_want or sname == 'np', (sname, n_ok, n_want)
        info['sets'][sname] = dict(n_mol=n_ok, n_want=n_want, truth_not_in_cand=n_notin, no_cand=n_empty, dup_truth_rows_dropped=n_dup)
        print('[o6 label]', sname, info['sets'][sname], flush=True)
    X = np.concatenate(Xs); Y = np.concatenate(Ys); S = np.concatenate(Ss); G = np.concatenate(Gs); Q = np.concatenate(Qs)
    ug = np.unique(G)
    assert len(ug) == gi and all(Y[G == g].sum() == 1 for g in ug[:: max(1, len(ug) // 500)]), '正は group ごとに 1'
    assert int(Y.sum()) == gi
    fn = os.path.join(od, 'sim_rank_rows_nofp.npz')
    np.savez_compressed(fn, X=X, Y=Y, S=S, G=G, Q=Q, blocks=np.array(BLOCKS), sets=np.array([s for s, _, _ in SETS]))
    open(os.path.join(od, 'README.md'), 'w').write(
        f'# PROP-103 O6 simulated ranker rows (seed {seed})\n\nBuilt by scripts/p103_s1_o6rows.py (own code, engine 2 feature functions). '
        f'{X.shape[0]:,} rows x {X.shape[1]} features, {gi} groups.\n')
    info.update(rows=int(X.shape[0]), groups=gi, pos=int(Y.sum()), npz=fn, sha256=_sha(fn),
                rows_per_group_median=float(np.median(np.bincount(G))), feat_meta=json.load(open(os.path.join(od, 'feat_meta.json'))))
    os.makedirs(EV, exist_ok=True)
    json.dump(info, open(os.path.join(EV if not limit else od, f'o6_rows_seed{seed}.json'), 'w'), indent=1, ensure_ascii=False)
    print('[o6 label] DONE', json.dumps({k: info[k] for k in ('rows', 'groups', 'pos', 'sha256')}), flush=True)


def _mk(s):
    from casmi.metric import metric_key
    try:
        return metric_key(s)
    except Exception:
        return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['feat', 'label'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0, help='smoke: 先頭 2 集合を N 分子だけ (feat のみ、出力は smoke<seed>)')
    a = ap.parse_args()
    stage_feat(a.seed, a.limit) if a.stage == 'feat' else stage_label(a.seed, a.limit)
