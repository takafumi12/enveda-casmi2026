"""PROP-130 段 1: J (c2) 3 set (j_alt・j_e180・j_np) の e1 の特徴を、H・9 lane・NB と同じ 1 つの注入の関数で作る (.venv_fwd、GPU)。
p128_h.py は変えずに部品 (NB の器・hj_parts・hj_check) を import し、問いの loop だけをここに書く。

器 = p128_h と同じ (data/processed/p128/nb/p128_e1.ipynb の cell 0〜11、comp = p033/panels/mb116、Q・own D は H・J 抜き = hj_parts、
     sha を hj_check で assert)。候補 = p130/cands/<set>.parquet (p130_s1 --stage cands、A の集合の全候補、set のモード、生成なし)。
隠し方 (rules_pre_v3 の j_e1_hide = H の h と同じ class 2): 正解の構造の train の sid = 問いの行の sid ∪ 正解の metric key を共有する sid
     (p100/train_mkeys) の library の行を全部隠す。他の H・J は見える。問いの行の sid の metric key が 1 種類であることを assert、
     j_e180 は queries_v1 の hide_sids が隠す集合に含まれることも assert。panel の truth.parquet の key との一致は数えて記す
出力: data/processed/p130/hfeat/<set>/c<k>of<n>.pkl (git 外、p128_h と同じ形: rec[molecule_id] = dict(M, ok, key, ...)、meta)
usage:
  P128_MODE=set CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p130_h.py \
     --set j_e180 --chunk 0/2 [--limit 5 --tag test]
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p128_h as H8  # noqa: E402  (p103_s3_nbrun・p096_nbrun・p100_rows を読む)

R, PR100, PR = H8.R, H8.PR100, H8.PR
OUT = os.path.join(PR, 'p130/hfeat')
SETS = ('j_alt', 'j_e180', 'j_np')


def log(*a):
    print('[p130 h]', *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=SETS)
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    assert os.environ.get('P128_MODE') == 'set', 'P128_MODE=set で回す'
    cands = os.path.join(PR, 'p130/cands', a.set + '.parquet')
    assert os.path.exists(cands), cands
    os.environ['P128_CANDS'] = cands
    k, n = map(int, a.chunk.split('/'))
    od = os.path.join(OUT, a.set + (('_' + a.tag) if a.tag else ''))
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    kroot, wk = R.setup(os.path.join(od, f'work_c{k}of{n}'), H8.COMP, {})
    cells = H8.hj_parts(R.patched(R.code_cells(H8.NB), kroot))
    last = R.one(cells, H8.LAST_CELL)
    assert last == 11 and cells[last + 1].startswith('# all molecules -> base lists'), last
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'In': []}
    t0 = time.time()
    for i, c in enumerate(cells[:last + 1]):
        exec(compile(c, f'p130nb:{i}', 'exec'), ns)
    import numpy as np, pandas as pd
    E, L, chem = ns['E'], ns['L'], ns['chem']
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda' and ns['P128_MODE'] == 'set', (ns['IS_RERUN'], ns['dev'])
    m0 = pd.read_parquet(os.path.join(H8.SPEC_FULL, 'spec_meta.parquet'))
    m1_ = pd.read_parquet(os.path.join(wk, 'work', 'spec_meta.parquet'))
    assert len(m0) == len(m1_) == len(L.sid) and all(m0[c].equals(m1_[c]) for c in m0.columns) and (m0.sid.values == L.sid).all(), 'spec cache が p100_rows の物と違う'
    parts = H8.hj_check(ns)
    log('NB cell 0-11 ok', round(time.time() - t0, 1), 's、library', len(L.sid))
    from casmi.engine import FEATURES as F1
    import v1engine  # noqa: F401
    EXC = {'m': None}
    _run0 = E.run

    def _run(spectra, target, **kw):
        assert not kw, kw
        return _run0(spectra, target, exclude=EXC['m'])
    E.run = _run
    o = np.argsort(L.sid, kind='stable'); ss = L.sid[o]
    sid_rows = lambda s: o[np.searchsorted(ss, s, 'left'):np.searchsorted(ss, s, 'right')]
    MK = pd.read_parquet(H8.MK_CACHE); sid_mk = dict(zip(MK.sid.astype(int), MK.mkey))
    mk2sids = MK.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
    pdir = PR100.QPANELS[a.set]
    te = pd.read_parquet(os.path.join(pdir, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
    G = dict(list(te.groupby('molecule_id', sort=False)))
    TR = pd.read_parquet(os.path.join(pdir, 'truth.parquet')); TR['molecule_id'] = TR.molecule_id.astype(str)
    tkey = dict(zip(TR.molecule_id, TR.key))
    QV = {}
    if a.set == 'j_e180':
        Q = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); Q = Q[Q.panel == 'j_e180']
        QV = {str(m): set(int(x) for x in hs) for m, hs in zip(Q.molecule_id, Q.hide_sids)}
    CT = pd.read_parquet(cands, columns=['molecule_id'])
    qids = list(dict.fromkeys(CT.molecule_id.astype(str)))
    jobs = []
    cnt = dict(groups=0, empty=0, errors=0, analog_leak=0, hide_sids=0, hide_rows=0, tkey_eq_qmkey=0, tkey_ne_qmkey=0, qv_checked=0)
    for q in qids:
        g = G[q]
        rs = sorted(set(L.sid[g.spectrum_id.values.astype(np.int64)].tolist()))
        mks = {sid_mk.get(x) for x in rs}
        assert len(mks) == 1 and None not in mks, (q, '問いの行の sid の metric key が 1 種類でない', mks)
        mk = next(iter(mks))
        cnt['tkey_eq_qmkey' if tkey.get(q) == mk else 'tkey_ne_qmkey'] += 1
        hs = sorted(set(rs) | set(mk2sids.get(mk, [])))
        if q in QV:
            assert QV[q] <= set(hs), (q, 'queries_v1 の hide_sids が隠す集合に無い', sorted(QV[q] - set(hs))[:5])
            cnt['qv_checked'] += 1
        jobs.append((q, g, hs))
    if a.set == 'j_e180':
        assert cnt['qv_checked'] == len(jobs), cnt
    jobs = jobs[k::n]
    if a.limit:
        jobs = jobs[:a.limit]
    REC = {}
    t1 = time.time()
    for qi, (q, g, hs) in enumerate(jobs):
        g = g.reset_index(drop=True)
        nm = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values)
        nms = nm[np.isfinite(nm)]
        if not len(nms):
            cnt['empty'] += 1; continue
        target = float(np.median(nms))
        spectra = PR100.spectra_of(g, chem, np)
        msk = np.zeros(len(L.sid), bool)
        rr = np.concatenate([sid_rows(x) for x in hs])
        assert len(rr) and set(g.spectrum_id.astype(np.int64)) <= set(rr.tolist()), (q, '問いの行が隠す行に無い')
        msk[rr] = True
        cnt['hide_sids'] += len(hs); cnt['hide_rows'] += int(len(rr))
        ts = time.time()
        try:
            EXC['m'] = msk
            ns['mid'] = q
            ns['_Q102'].set_query(g.iloc[:16])
            C, X, F, names, info = ns['_v102_run'](spectra, target)
            EXC['m'] = None
            an = set(int(x[0]) for x in (E._last_an or []))
            leak = bool(an & set(hs))
            cnt['analog_leak'] += int(leak)
            if len(C.pid) == 0:
                cnt['empty'] += 1; continue
            M = np.concatenate([X, F], 1).astype(np.float32)
            REC[q] = dict(M=M, ok=ns['P128']['ok'][q], key=list(C.key), smiles=list(C.smiles), pid=np.asarray(C.pid, np.int64),
                          train_sid=np.asarray(C.train_sid, np.int64), lib_max=float(info.get('lib_max', 0.0)), secs=round(time.time() - ts, 2), an_leak=leak)
            assert int(REC[q]['ok'].sum()) == len(C.pid), (q, '注入の本数と候補の本数')
            cnt['groups'] += 1
        except Exception as e:
            EXC['m'] = None
            cnt['errors'] += 1
            print('ERROR', q, repr(e), flush=True)
            if cnt['errors'] > 20:
                raise
        if (qi + 1) % 25 == 0:
            log(f'{qi + 1}/{len(jobs)} {time.time() - t1:.0f}s groups {cnt["groups"]}')
    assert cnt['groups'] > 0 and cnt['errors'] <= max(2, 0.01 * len(jobs)), cnt
    assert cnt['analog_leak'] == 0, cnt
    cols = list(F1) + list(ns['V'].names)
    assert len(cols) == next(iter(REC.values()))['M'].shape[1]
    meta = dict(set=a.set, chunk=a.chunk, parts=parts, n_jobs=len(jobs), cnt=cnt, cols=cols, rk_feats=list(ns['RK_FEATS']), stats=dict(ns['_INJ'].stats),
                nb=H8.NB, hide='class 2 (H の h と同じ): 問いの行の sid ∪ 正解の metric key の sid', setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1))
    pickle.dump(dict(rec=REC, meta=meta), open(outp + '.tmp', 'wb'))
    os.replace(outp + '.tmp', outp)
    log('DONE', json.dumps({k_: v for k_, v in meta.items() if k_ not in ('cols', 'rk_feats', 'parts')}))


if __name__ == '__main__':
    main()
