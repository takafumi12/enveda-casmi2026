"""PROP-103 段 1 O5: engine 2 の 1 本目の ranker (a) "pv" の学習行 (prvsiyan `casmi26-ranker-features/rank_train.npz` の代わり) を
自前のコードで作る。

回収版 make_ranker3.py (data/external/cubres_enveda_casmi/.../ranker_lineage/original_sources) の build の組み立てを、engine 2 の関数
(本線の casmi_engine.py の build_index・compute_channels・compute_frag・blk_base = pv.rank_features の 31 列、use_fp=True) で行う:
  - query 集合 2 つ: A = enveda-np-examples 250 分子 (make_ranker3 の c2_np_recs2)、B = "569 obscure held-out" 分子 (hard_feats)
  - 各分子 2 回: M=0 class-1 の模擬 (library から query の library の行を全部除く) / M=1 class-2 の模擬 (library から
    その集合の正解の構造 (metric key) の行を全部除く。構造は pool に残す)。O6 の S と同じ定義
  - FP の 12 列 (15-20・25-30) = 公開の FPNet v2 (casmi26-fp-models-v2 の fp_single_s2・fp_merged_m1、engine 2 が読む重み) の
    raw logits (pv_fp.molecule_logits)。make_ranker3 の A-cache・B-cache の代わりに自分で計算する
  - 候補 pool = COCONUT bank (e2ag q の kroot、元の bank = 群の isolation) ∪ train の構造、±10 ppm (空なら 30 ppm)
  - 出力の形は rank_train.npz と同じ: X (n, 31) float32・Y float64・M float64・G int64 (分子の番号、M=0・1 で同じ) + Q int8 (集合)
決めたこと (回収版のコードに無い点、記録):
  - B の 569 = FPNet v2 の学習で val に回った構造から選ぶ (make_ranker3 の "held-out" = FPNet の学習の外)。val は公開の元の
    build_dataset.py の規則で作り直す: 使える spectrum (precursor が有限・peak ≥ 3・|precursor_error_ppm| ≤ 20) の NP_LIBS の
    構造で coconut_clean (O3 の c10 = COCONUT 10-2026、元は 09-2026) にあるもの を sorted → np-examples を除き
    default_rng(0).choice(2,500)。版の差で val は完全には一致しない (要確認、下の FP の記憶の検査で記述)
    その中から無作為 (seed) に、評価 panel (E180_400・MB116) の正解の key を除いて選ぶ。A は 250 全部 (jnp_c1 の正解を含む、元と同じ)
  - B の query の spectrum = その構造の train の最初の行の library の行を train の順に 5 本まで (元の model_logits_hard.py の選び方)。
    A は np-examples の行を 16 本まで (O6 と同じ)。collision energy は train の collision_energy_ev
  - B の M=0 は query の library ごとに index を作り直す (library の行を全部除く)。M=1 は B の正解の key の行を全部除く 1 回
  - 正解が候補に無い分子は捨て、無作為の順で N 分子に達するまで足す (×1.25 を抜く)。同じ key の候補は最初の 1 行を正・残りを落とす
  - CFG.N_ANALOG = 200 (本線の runner と同じ = 推論の特徴の分布。元の学習行は 80 本で、推論の 200 本とずれていた、PROP-101 R6)
  - FP の記憶の検査 (記述): 分子ごとに z と正解の 6,930 bit の AUC を A・B・対照 C (val に入らない NP_LIBS の構造 200、同じ選び方) で
    並べる。B が val (FPNet の学習の外) なら B の AUC は C より低いはず
段:
  feat  (.venv_fwd、CPU の torch): → data/processed/p103/o5/rows/seed<k>/feat_<set>.pkl・feat_meta.json
  label (.venv、rdkit 2026.3.3): → data/processed/p103/o5/rows/seed<k>/rank_train.npz と evidence p103-s1/o5_rows_seed<k>.json
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_o5rows.py --stage feat --seed 0
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s1_o5rows.py --stage label --seed 0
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
OUT = os.path.join(MAIN, 'processed/p103/o5/rows')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1')
ENG = os.path.join(MAIN, 'processed/p103/e2ag/q/e2k25/e180_400/eng')
KROOT = os.path.join(MAIN, 'processed/p103/e2ag/q/e2k25/e180_400/kroot/input')
FP_MODELS = [os.path.join(KROOT, 'casmi26-fp-models-v2', f) for f in ('fp_merged_m1.pt', 'fp_single_s2.pt')]
TRAIN = os.path.join(MAIN, 'raw/train.parquet')
GROUPS = os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet')
COCO_CLEAN = os.path.join(MAIN, 'processed/p103/o3/c10/coconut_clean.parquet')
PANELS = [os.path.join(MAIN, 'processed/p033/panels', p, 'truth.parquet') for p in ('e180_400', 'mb116')]
NP_LIBS = {'enveda-np-examples', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'drug_plus', 'masaryk'}
SETS = (('np', 250), ('hard', 569))
OVERSAMPLE = 1.25
MAX_SPEC_NP = 16
MAX_SPEC_HARD = 5
N_CTRL = 200


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def val_extras(lib, ik, prec, npk, ppm):
    """公開の元の build_dataset.py の structure-level split (VAL = np-examples ∪ rng(0) で 2,500) を手元の train と coconut_clean で"""
    import numpy as np
    import pandas as pd
    ok = np.isfinite(prec) & (npk >= 3)
    ok &= ~(np.isfinite(ppm) & (np.abs(ppm) > 20))
    ok &= np.asarray([isinstance(k, str) for k in ik])
    coco = set(pd.read_parquet(COCO_CLEAN, columns=['ik14']).ik14)
    inl = ok & np.isin(lib, list(NP_LIBS))
    np_keys = np.array(sorted({k for k in ik[inl] if k in coco}))
    forced = set(ik[ok & (lib == 'enveda-np-examples')])
    rng = np.random.default_rng(0)
    pool = np.array([k for k in np_keys if k not in forced])
    val_extra = rng.choice(pool, size=min(2500, len(pool)), replace=False).tolist()
    st = dict(usable_spectra=int(ok.sum()), usable_structs=int(len(set(ik[ok]))), np_keys=int(len(np_keys)), forced=int(len(forced)),
              pool=int(len(pool)), val_extra=int(len(val_extra)),
              ref_legacy=dict(usable_spectra=2334531, usable_structs=273983))
    return val_extra, set(np_keys.tolist()) - forced, st


def _auc(z, y):
    import numpy as np
    y = y.astype(bool)
    if y.all() or not y.any():
        return float('nan')
    r = np.argsort(np.argsort(z, kind='mergesort'), kind='mergesort') + 1.0
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stage_feat(seed: int, limit: int = 0):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    torch.set_num_threads(workers)
    sys.path.insert(0, ENG)
    os.environ['P085_INJ'] = os.path.join(OUT, 'empty_inj.json')
    os.makedirs(OUT, exist_ok=True)
    json.dump({}, open(os.environ['P085_INJ'], 'w'))
    import casmi_engine as E
    import pv_fp
    E.CFG.N_ANALOG = 200
    coco_dir = os.path.dirname(E.find('coco_fp.npy'))
    E.find = (lambda _f: (lambda n: os.path.join(coco_dir, 'fp_bits.npy') if n == 'fp_bits.npy' else _f(n)))(E.find)
    assert all(os.path.exists(p) for p in FP_MODELS), FP_MODELS
    single, merged, _ = pv_fp.load_fp_models(FP_MODELS, 'cpu')
    assert single and merged, ('FPNet の読み込み', len(single), len(merged))
    models = (single, merged, 'cpu')
    od = os.path.join(OUT, f'seed{seed}' if not limit else f'smoke{seed}')
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    L = E.load_library(TRAIN)
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'normalized_smiles', 'adduct', 'ionization_mode', 'instrument_type',
                                      'precursor_error_ppm', 'collision_energy_ev'])
    lib = np.asarray(t.column('ingest_lib').to_pylist(), dtype=object)
    g = pd.read_parquet(GROUPS, columns=['normalized_smiles', 'metric_key'])
    km = dict(zip(g.normalized_smiles, g.metric_key))
    rkey = np.asarray([km.get(s) for s in t.column('normalized_smiles').to_pylist()], dtype=object)
    assert len(lib) == len(L['prec']) == len(rkey) and (rkey != None).mean() > 0.99, 'train の行と metric key の対応'  # noqa: E711
    ce = t.column('collision_energy_ev').to_pylist()
    ppm = t.column('precursor_error_ppm').to_numpy(zero_copy_only=False).astype(np.float64)
    vx, nonval, vst = val_extras(lib, L['ik'], L['prec'], np.diff(L['off']), ppm)
    E.log(f'[o5] val の作り直し {json.dumps(vst)}')
    # --- pool = COCONUT bank ∪ train の構造 (O6 と同じ)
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
    E.log(f'[o5] pool {len(o):,}; library rows with pool row {(row_p0 >= 0).mean():.4f}')
    meta = dict(seed=seed, coco_dir=coco_dir, fp_models={os.path.basename(p): _sha(p) for p in FP_MODELS}, val=vst,
                n_pool=int(len(o)), n_analog=E.CFG.N_ANALOG, sets={})
    excl = set()
    for p in PANELS:
        excl |= set(pd.read_parquet(p).key.astype(str))
    ik = L['ik']
    first = pd.DataFrame({'ik': ik, 'row': np.arange(len(ik))}).dropna().drop_duplicates('ik').set_index('ik').row
    rows_of = pd.Series(np.arange(len(ik))).groupby(pd.Series(ik)).apply(np.asarray)

    def qrows_of(k, nmax, rng, ql=None):
        rr = rows_of[k]
        ql = ql or lib[rr[0]]
        rr = rr[lib[rr] == ql]
        if nmax == MAX_SPEC_NP and len(rr) > nmax:
            rr = np.sort(rng.choice(rr, nmax, replace=False))
        return rr[:nmax], ql

    def mk_te(qrows, mids):
        return pd.DataFrame({'molecule_id': mids,
                             'ms2_mzs': [L['mz'][L['off'][r]:L['off'][r + 1]] for r in qrows],
                             'ms2_normalized_intensities': [L['it'][L['off'][r]:L['off'][r + 1]] for r in qrows],
                             'precursor_mz': L['prec'][qrows], 'adduct': t.column('adduct').take(qrows).to_pylist(),
                             'ionization_mode': t.column('ionization_mode').take(qrows).to_pylist(),
                             'instrument_type': t.column('instrument_type').take(qrows).to_pylist(),
                             'collision_energy_ev': [ce[r] if ce[r] else [] for r in qrows]})   # 欠けは [] → parse_ce が 25.0 (nan にしない)

    def channels(drop, te):
        L['row_p'] = np.where(drop, -1, row_p0)
        I = E.build_index(L)
        _, rs = E.compute_channels(L, I, models, te)
        del I
        return {r['mid']: r for r in rs}

    for qi, (sname, n_want) in enumerate(SETS):
        if limit:
            n_want = limit
        fo = os.path.join(od, f'feat_{sname}.pkl')
        if os.path.exists(fo):
            E.log(f'[o5] {sname} 済み → 飛ばす'); continue
        rng = np.random.default_rng(10500 + 100 * seed + qi)
        if sname == 'np':
            iks = sorted(set(ik[lib == 'enveda-np-examples']))
            assert len(iks) == 250, len(iks)
            if limit:
                iks = iks[:limit]
        else:
            cand = [k for k in vx if rkey[first[k]] not in excl]
            iks = list(rng.permutation(np.asarray(cand, dtype=object)))[: int(np.ceil(n_want * OVERSAMPLE))]
        mol, seen = [], set()   # (mid, ik, metric key, query rows, query lib)
        for k in iks:
            mkey = rkey[first[k]]
            if mkey is None or mkey in seen:
                continue
            seen.add(mkey)
            if sname == 'np':   # A の query は np-examples の行 (最初の行の library ではない)
                rr, ql = qrows_of(k, MAX_SPEC_NP, rng, 'enveda-np-examples')
            else:
                rr, ql = qrows_of(k, MAX_SPEC_HARD, rng)
            assert len(rr), (sname, k)
            mol.append((f'{sname}|{mkey}', k, mkey, rr, ql))
        kset = {m[2] for m in mol}
        drop1 = np.isin(rkey, list(kset))
        te_all = mk_te(np.concatenate([m[3] for m in mol]), [m[0] for m in mol for _ in m[3]])
        r1 = channels(drop1, te_all)
        r0 = {}
        for ql in sorted({m[4] for m in mol}):
            sub = [m for m in mol if m[4] == ql]
            te = mk_te(np.concatenate([m[3] for m in sub]), [m[0] for m in sub for _ in m[3]])
            r0.update(channels(lib == ql, te))
            E.log(f'[o5] {sname} M=0 library {ql}: {len(sub)} 分子')
        a_list = [r0[m[0]] for m in mol]
        E.compute_frag(a_list, workers)
        out, aucs = {}, []
        for m in mol:
            a, b = r0[m[0]], r1[m[0]]
            b.pop('specs', None)
            assert np.array_equal(a['cand'], b['cand']), ('M=0・M=1 の候補が違う', m[0])
            if not len(a['cand']):
                continue
            assert a['zlog'] is not None and b['zlog'] is not None, ('FPNet の z が無い', m[0])
            for k_ in ('frag', 'frag_ad', 'frag_mean', 'frag_pol'):
                b[k_] = a[k_]
            cfp = E.pool_fps(a['cand'])
            X = [E.blk_base(r, cfp).astype(np.float32) for r in (a, b)]
            assert X[0].shape[1] == 31 and np.isfinite(X[0]).all() and np.isfinite(X[1]).all(), m[0]
            tf = E.fp_and_mass(L['smi'][first[m[1]]])
            if tf is not None:
                aucs.append(_auc(a['zlog'], np.unpackbits(tf[0])[:6930]))
            out[m[0]] = dict(smiles=P['smiles'][a['cand']].tolist(), X0=X[0], X1=X[1], qlib=m[4], n_spec=int(len(m[3])),
                             lib0=float(a['lib'].max()), lib1=float(b['lib'].max()))
        fpnz = np.mean([np.abs(v['X0'][:, 15:21]).sum() > 0 for v in out.values()])
        assert len(out) > 0.5 * len(mol) and fpnz > 0.99, (sname, len(out), len(mol), fpnz)
        pickle.dump(dict(set=sname, qi=qi, order=[m[0] for m in mol], feats=out, n_want=n_want), open(fo, 'wb'))
        meta['sets'][sname] = dict(n_mol=len(mol), n_mol_with_cand=len(out), n_rows=int(sum(len(v['smiles']) for v in out.values())),
                                   qlibs=pd.Series([m[4] for m in mol]).value_counts().to_dict(), fp_cols_nonzero=float(fpnz),
                                   zlog_auc_median=float(np.nanmedian(aucs)), zlog_auc_mean=float(np.nanmean(aucs)))
        E.log(f'[o5] {sname}: {json.dumps(meta["sets"][sname])}')
        json.dump(meta, open(os.path.join(od, f'feat_meta_{sname}.json'), 'w'), indent=1)
    # --- FP の記憶の検査の対照 C: val に入らない NP_LIBS の構造 (np-examples・val を除く)、B と同じ選び方
    if 'ctrl' not in meta:
        rng = np.random.default_rng(10590 + seed)
        cpool = sorted(k for k in nonval - set(vx) if rkey[first[k]] not in excl)
        aucs = []
        for k in rng.permutation(np.asarray(cpool, dtype=object))[: (limit or N_CTRL)]:
            rr, _ = qrows_of(k, MAX_SPEC_HARD, rng)
            te = mk_te(rr, ['c'] * len(rr))
            specs = []
            for r in te.itertuples():
                a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
                k_ = a_ <= float(r.precursor_mz) + 2.0
                a_, b_ = a_[k_], b_[k_]
                specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
            modes = np.where(te.ionization_mode.astype(str).values == 'positive', 1.0, -1.0)
            z = pv_fp.molecule_logits(models, specs, te.precursor_mz.values.astype(np.float32), list(te.adduct.astype(str)),
                                      list(te.instrument_type.astype(str)), np.array([E.parse_ce(v) for v in te.collision_energy_ev], np.float32), modes)
            tf = E.fp_and_mass(L['smi'][first[k]])
            if z is not None and tf is not None:
                aucs.append(_auc(z, np.unpackbits(tf[0])[:6930]))
        meta['ctrl'] = dict(n=len(aucs), zlog_auc_median=float(np.nanmedian(aucs)), zlog_auc_mean=float(np.nanmean(aucs)))
        E.log(f'[o5] ctrl: {json.dumps(meta["ctrl"])}')
    meta['secs'] = round(time.time() - t0)
    json.dump(meta, open(os.path.join(od, 'feat_meta.json'), 'w'), indent=1)
    E.log('[o5] feat DONE')


def stage_label(seed: int, limit: int = 0):
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from multiprocessing import Pool
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    od = os.path.join(OUT, f'seed{seed}' if not limit else f'smoke{seed}')
    Xs, Ys, Ms, Gs, Qs = [], [], [], [], []
    info = dict(seed=seed, sets={})
    gi = 0
    for qi, (sname, n_want) in enumerate(SETS):
        if limit:
            n_want = limit
        d = pickle.load(open(os.path.join(od, f'feat_{sname}.pkl'), 'rb'))
        F = d['feats']
        allsmi = sorted({s for v in F.values() for s in v['smiles']})
        with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as p:
            mk = dict(zip(allsmi, p.map(_mk, allsmi, chunksize=256)))
        n_ok = n_notin = n_dup = n_empty = 0
        lib_pos0 = []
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
            y = np.zeros(len(kk)); y[hit[0]] = 1; y = y[keep]
            lib_pos0.append(float(v['X0'][hit[0], 0] > 0))
            for s, X in ((0, v['X0']), (1, v['X1'])):
                Xs.append(X[keep]); Ys.append(y); Ms.append(np.full(len(y), float(s)))
                Gs.append(np.full(len(y), gi, np.int64)); Qs.append(np.full(len(y), qi, np.int8))
            gi += 1
            n_ok += 1
        assert n_ok == n_want or sname == 'np', (sname, n_ok, n_want)
        info['sets'][sname] = dict(n_mol=n_ok, n_want=n_want, truth_not_in_cand=n_notin, no_cand=n_empty, dup_truth_rows_dropped=n_dup,
                                   m0_truth_lib_pos=float(np.mean(lib_pos0)))
        print('[o5 label]', sname, info['sets'][sname], flush=True)
    X = np.concatenate(Xs); Y = np.concatenate(Ys); M = np.concatenate(Ms); G = np.concatenate(Gs); Q = np.concatenate(Qs)
    assert int(Y.sum()) == 2 * gi and X.shape[1] == 31
    assert np.abs(X[:, 15:21]).sum(1).astype(bool).mean() > 0.99, 'FP の列が 0 の行が多い'
    fn = os.path.join(od, 'rank_train.npz')
    np.savez_compressed(fn, X=X.astype(np.float32), Y=Y, M=M, G=G, Q=Q)
    info.update(rows=int(X.shape[0]), groups=2 * gi, molecules=gi, pos=int(Y.sum()), npz=fn, sha256=_sha(fn),
                rows_per_group_median=float(np.median(np.bincount(G))) / 2, feat_meta=json.load(open(os.path.join(od, 'feat_meta.json'))),
                ref_prvsiyan=dict(rows=142762, groups=1638, molecules=819, m0_truth_lib_pos=dict(A=1.00, B=0.54)))
    os.makedirs(EV, exist_ok=True)
    json.dump(info, open(os.path.join(EV if not limit else od, f'o5_rows_seed{seed}.json'), 'w'), indent=1, ensure_ascii=False)
    print('[o5 label] DONE', json.dumps({k: info[k] for k in ('rows', 'groups', 'pos', 'sha256')}), flush=True)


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
    ap.add_argument('--limit', type=int, default=0, help='smoke: 各集合を N 分子だけ (出力は smoke<seed>)')
    a = ap.parse_args()
    stage_feat(a.seed, a.limit) if a.stage == 'feat' else stage_label(a.seed, a.limit)
