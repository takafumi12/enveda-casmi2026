"""PROP-128 段 0 R6・段 1: H (h ∪ h_c1″)・J (J-c1np・J-c1x) の e1 の特徴を、9 lane・NB と**同じ 1 つの注入の関数**で作る (.venv_fwd、GPU)。

器 = data/processed/p128/nb/p128_e1.ipynb (δ′ の e1 写し NB + src/c128/inject.py の注入セル) の cell 0〜11 をそのまま exec
(p096_nbrun の setup・patched、/kaggle/input は p103_s3_nbrun と同じ自前の 4 本、comp = p033/panels/mb116 = library は全 train)。
cell 12 (分子の loop) の代わりに自前の loop で NB の `_v102_run(spectra, target)` (注入の glue 込み) を呼ぶ。違いは模擬の exclude だけ:
  E.run を包んで exclude= (library の spectrum を隠す bool mask) を渡す。組み立ては p100_rows の rows 分岐と同じ:
    h     (class 2): 正解の構造の library の行を全部隠す (m2、hide_sids の行)。c2・c3 の違い (drop_pids) は P.window にしか効かず、
                     set のモードでは窓を使わない (engine.py: 候補と生成だけ) ので候補の表 (A の集合) の側で反映済み
    h_c1  (class 1): 問いの library (libs) の正解の行 + K1 の R95 (p122/e1c1/extra、nc=False) + R95x (p123/e1c1/extra、nc=True、9 問いは上書き)
    j_np / j_alt   : --jc1 の型 (jmask の行を隠し readd の行を戻す)。drop は set では候補の表の側
候補 = 候補の表 (p128/cands/<set>.parquet、molecule_id = qid = '<lane>:<molecule_id>') を set のモードで注入、生成なし。
出力: data/processed/p128/hfeat/<set>/c<k>of<n>.pkl (git 外): rec[qid] = dict(M (n, 211) float32 = FEATURES + V1FE の names = capture と同じ列、
      ok (候補の表の行の順の計算できた印)、key、smiles、pid、lib_max、secs、an_leak) と meta (cols・rk_feats・stats・cnt)
usage:
  P128_MODE=set CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p128_h.py \
     --set h --chunk 0/2 [--limit 5] [--qids file]
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s3_nbrun  # noqa: E402,F401  (R.INPUTS を自前の 4 本にする)
import p096_nbrun as R  # noqa: E402
import p100_rows as PR100  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
NB = os.path.join(PR, 'p128/nb/p128_e1.ipynb')
COMP = os.path.join(PR, 'p033/panels/mb116')
SPEC_FULL = PR100.SPEC_FULL
OUT = os.path.join(PR, 'p128/hfeat')
SETS = {'h': dict(cands='h', q=os.path.join(PR, 'p103/s2/queries_v1.parquet')),
        'jnp': dict(cands='j_c1np', jc1=os.path.join(PR, 'p122/jc1')),
        'jx': dict(cands='j_c1x', jc1=os.path.join(PR, 'p123/jc1x_e1'))}
MK_CACHE = os.path.join(PR, 'p100/train_mkeys.parquet')   # p100_prep の train の metric key (sid → mkey)
C1X_P122 = os.path.join(PR, 'p122/e1c1/extra.parquet')
C1X_P123 = os.path.join(PR, 'p123/e1c1/extra.parquet')
LAST_CELL = '# [p128 注入]'
# 司令決定 (A) (11-04、K3): H・J の器だけ Q 4 本と own D を β″_abs の H・J の行と同じ「H・J 抜き」の版に差し替える
# (β″_abs の行 = p100_rows の QDIR (p096 all_q、--exclude-keys h_set --drop-j-keys) + p102_dcol の P103_OWN_D = p103/s2/dft_v1/own_d_s11
#  (p103/s2/p2・p122/e1c1・p122/e1j の行の meta の dcol.own_d・own_d_sha d958e250 で確認)。NB の資産 qfull・p103_own_d_full は全 train
#  = H・J の正解が学習内)。lane・NB は qfull のまま (v5・β″_abs と同じ非対称)。fp_bits は v2-pool と pool_v1 で同一 (md5 b32fa6ea)
HJ_QDIR = os.path.join(PR, 'p096/fpnet')
HJ_Q_SHA = {'fp_single_all_q_s7_last.pt': '651a3b17a37da93a93f5ee3c6cf7d68d7cb8f96598401dbbeb84a56920aaa2d0',
            'fp_merged_all_q_s7_last.pt': 'e206c458eb981586624121df63b4d41e7de25abce0ff764b657627716af41642',
            'fp_single_all_q_s17_last.pt': 'd6c9cfa02f78707dcf376239b74a87c6d251836df4fccb38976203a019d84774',
            'fp_merged_all_q_s17_last.pt': '0eb332577bd92cb7f95e5f691a7fcf0efb35a6280c2dc16209b61b4da4376c69'}
HJ_OWN_D = os.path.join(PR, 'p103/s2/dft_v1/own_d_s11/dft_ema.pt')
HJ_OWN_D_SHA = 'd958e2508d408a3f3680afbbb66cc4b1180a5fd21d355163428ece031ade62bc'
NB_OWN_D_SHA = '69d7ce7a3807d457980776785c451477d7f326f3538997d22a6315f8a2d5efd5'
PARTS_IN_LANE = False   # PROP-134: True なら lane の set にも hj_parts・hj_check を当てる (scripts/p134/hfeat.py が束縛し直す、既定は p128 のまま)


def hj_parts(cells):
    """H・J の器の cell 4・9 の Q と own D を H・J 抜きの版に差し替える (文字列の置換、各 1 回を assert)。cell 10 の P111_SHA は
    /kaggle/input の資産の sha の確認だけ (読む物を変えない) なので残す"""
    import re
    def sub(s, old, new):
        assert s.count(old) == 1, (old[:80], s.count(old))
        return s.replace(old, new)
    c4, c9 = cells[4], cells[9]
    m = re.search(r"^P096_Q_SHA = \{[^\n]*\}$", c4, re.M)
    assert m and 'qfull' in m.group(0), 'cell 4 の P096_Q_SHA'
    c4 = sub(c4, m.group(0), 'P096_Q_SHA = ' + repr(HJ_Q_SHA) + '   # [p128 H・J] H・J 抜きの Q (p096 all_q)')
    c4 = sub(c4, "P096_Q_DIR = os.path.dirname(find('fp_single_all_qfull_s7_last.pt'))", f"P096_Q_DIR = {HJ_QDIR!r}   # [p128 H・J]")
    c9 = sub(c9, "QNETS = {7: ('fp_single_all_qfull_s7_last.pt', 'fp_merged_all_qfull_s7_last.pt'), 17: ('fp_single_all_qfull_s17_last.pt', 'fp_merged_all_qfull_s17_last.pt')}",
             "QNETS = {7: ('fp_single_all_q_s7_last.pt', 'fp_merged_all_q_s7_last.pt'), 17: ('fp_single_all_q_s17_last.pt', 'fp_merged_all_q_s17_last.pt')}   # [p128 H・J]")
    c9 = sub(c9, "_FE102 = [os.path.join(P102S_DS, 'p103_own_d_full.pt')]", f"_FE102 = [{HJ_OWN_D!r}]   # [p128 H・J] H・J 抜きの own D")
    c9 = sub(c9, f"assert sha256(_FE102[0]) == '{NB_OWN_D_SHA}'", f"assert sha256(_FE102[0]) == '{HJ_OWN_D_SHA}'")
    out = list(cells); out[4], out[9] = c4, c9
    return out


def hj_check(ns):
    """exec の後: H・J の器が読んだ Q・D が H・J 抜きの版であること (LOADED = q・s11)。返り値は meta に残す"""
    import hashlib
    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        return h.hexdigest()
    assert ns['P096_Q_DIR'] == HJ_QDIR, ns['P096_Q_DIR']
    names = [x for pr in ns['QNETS'].values() for x in pr]
    assert sorted(names) == sorted(HJ_Q_SHA) and all(sha(os.path.join(HJ_QDIR, f)) == HJ_Q_SHA[f] for f in names), names
    assert ns['_FE102'] == [HJ_OWN_D] and sha(HJ_OWN_D) == HJ_OWN_D_SHA, ns['_FE102']
    # (_P102_LOADED は cell 10 の P111_SHA の sha 計算でも qfull を記録するので読む物の証拠にならない。読む path は QNETS・_FE102 で決まる)
    return dict(q_dir=HJ_QDIR, q=HJ_Q_SHA, own_d=HJ_OWN_D, own_d_sha=HJ_OWN_D_SHA)


def log(*a):
    print('[p128 h]', *a, flush=True)


def c1x_table(pd, np):
    """h_c1″ の c1 の exclude に足す行: p122 の R95 (nc=False)、p123 の 9 問いは R95 + R95x で上書き (p123 の方が p122 の行を含むことを assert)"""
    a = pd.read_parquet(C1X_P122); a['nc'] = False
    b = pd.read_parquet(C1X_P123)
    a['molecule_id'] = a.molecule_id.astype(str); b['molecule_id'] = b.molecule_id.astype(str)
    out = {m: (g.row.values.astype(np.int64), g.lib.values.astype(np.int64), g.nc.values.astype(bool)) for m, g in a.groupby('molecule_id')}
    for m, g in b.groupby('molecule_id'):
        if m in out:
            assert set(out[m][0].tolist()) <= set(g.row.tolist()), (m, 'p123 の extra が p122 の R95 の行を含まない')
        out[m] = (g.row.values.astype(np.int64), g.lib.values.astype(np.int64), g.nc.values.astype(bool))
    return out


def lane_comp(name):
    import p114_spec as SP
    return SP.spec(name)['comp']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, help='h / jnp / jx / lane:<9 lane の名前> (H1: lane を模擬なしで、NB の loop と同じ値になるか)')
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--qids', default='', help='この file の qid だけ (1 行 1 qid)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    assert os.environ.get('P128_MODE') == 'set', 'P128_MODE=set で回す'
    LANE = a.set.split(':', 1)[1] if a.set.startswith('lane:') else None
    S = SETS[a.set] if LANE is None else dict(cands=LANE, comp=lane_comp(LANE))
    cands = os.path.join(PR, 'p128/cands', S['cands'] + '.parquet')
    assert os.path.exists(cands), cands
    os.environ['P128_CANDS'] = cands
    k, n = map(int, a.chunk.split('/'))
    od = os.path.join(OUT, a.set.replace(':', '_') + (('_' + a.tag) if a.tag else ''))
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    comp = S.get('comp', COMP)
    kroot, wk = R.setup(os.path.join(od, f'work_c{k}of{n}'), comp, {})
    cells = R.patched(R.code_cells(NB), kroot)
    if LANE is None or PARTS_IN_LANE:
        cells = hj_parts(cells)   # 司令決定 (A): H・J の器だけ Q・own D を H・J 抜きの版に
    last = R.one(cells, LAST_CELL)
    assert last == 11 and cells[last + 1].startswith('# all molecules -> base lists'), last
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'In': []}
    t0 = time.time()
    for i, c in enumerate(cells[:last + 1]):
        exec(compile(c, f'p128nb:{i}', 'exec'), ns)
    import numpy as np, pandas as pd
    E, L, chem, INJ = ns['E'], ns['L'], ns['chem'], ns['_INJ']
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda' and ns['P128_MODE'] == 'set', (ns['IS_RERUN'], ns['dev'])
    # library の行の番号が p100_rows (H の模擬の exclude の行) と同じ spec cache であること
    m0 = pd.read_parquet(os.path.join(SPEC_FULL, 'spec_meta.parquet'))
    m1_ = pd.read_parquet(os.path.join(wk, 'work', 'spec_meta.parquet'))
    if LANE is None:
      assert len(m0) == len(m1_) == len(L.sid) and all(m0[c].equals(m1_[c]) for c in m0.columns) and (m0.sid.values == L.sid).all(), 'spec cache が p100_rows の物と違う'
    parts = hj_check(ns) if (LANE is None or PARTS_IN_LANE) else dict(q_dir=ns['P096_Q_DIR'], own_d=ns['_FE102'][0], nb_assets='qfull')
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
    CT = pd.read_parquet(cands, columns=['molecule_id'])
    qids = list(dict.fromkeys(CT.molecule_id.astype(str)))
    jobs = []
    if LANE is not None:
        te = pd.read_parquet(os.path.join(comp, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
        G = dict(list(te.groupby('molecule_id', sort=False)))
        jobs = [(q, 'lane', q, G[q], 'lane') for q in qids]
    elif a.set == 'h':
        Q = pd.read_parquet(S['q']); Q = Q[Q.panel == 'h']; Q['molecule_id'] = Q.molecule_id.astype(str)
        QT = Q.set_index('molecule_id')
        te = pd.read_parquet(os.path.join(PR100.QPANELS['h'], 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
        G = dict(list(te.groupby('molecule_id', sort=False)))
        C1X = c1x_table(pd, np)
        # p100_rows は drop != '' (multi_sid・no_pool) の問いを回さなかったので hide_sids が空。β″_abs の H の集合には入っている (h 22・h_c1 11 qid)
        # → p100_prep と同じ規則 (問いの行の sid ∪ 正解の metric key を共有する train の sid) で隠す集合を作る。問いの行の sid が全部正解の key と
        #   同じことを assert (multi_sid = 同じ構造の sid が複数、11-03 で 23 問い全部が該当)
        MK = pd.read_parquet(MK_CACHE); sid_mk = dict(zip(MK.sid.astype(int), MK.mkey))
        mk2sids = MK.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
        for q in qids:
            lane, mid = q.split(':', 1)
            r = QT.loc[mid]
            hs = [int(x) for x in r.hide_sids]
            if r['drop'] != '':
                assert not hs and r['drop'] in ('multi_sid', 'no_pool'), (mid, r['drop'], len(hs))
                rs = set(L.sid[np.asarray(r.rows, np.int64)].tolist())
                assert all(sid_mk[x] in set(r.truth_keys) for x in rs), (mid, '問いの行の sid の key が正解と違う')
                hs = sorted(rs | {x for k in r.truth_keys for x in mk2sids.get(k, [])})
            jobs.append((q, lane, mid, G[mid], dict(sid=int(r.sid), rsids=sorted(set(L.sid[np.asarray(r.rows, np.int64)].tolist())), libs=list(r.libs),
                                                   hide_sids=hs, drop=r['drop'])))
    else:
        J = pd.read_parquet(os.path.join(S['jc1'], 'queries.parquet')); J['molecule_id'] = J.molecule_id.astype(str)
        z = np.load(os.path.join(S['jc1'], 'jmask.npz')); rd = pd.read_parquet(os.path.join(S['jc1'], 'readd.parquet'))
        assert (L.lib[z['jrows']] == z['jlib']).all(), 'J の行と Library の食い違い'
        READD = {m: (g.row.values.astype(np.int64), g.lib.values.astype(np.int64)) for m, g in rd.groupby(rd.molecule_id.astype(str))}
        pan = dict(zip(J.molecule_id, J.panel))
        G = {}
        for p in set(pan.values()):
            te = pd.read_parquet(os.path.join(PR100.QPANELS[p], 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
            G.update(dict(list(te.groupby('molecule_id', sort=False))))
        for q in qids:
            jobs.append((q, a.set, q, G[q], None))
    if a.qids:
        want = set(open(a.qids).read().split())
        jobs = [j for j in jobs if j[0] in want]
        assert len(jobs) == len(want), ('--qids の問いが候補の表に無い', len(want) - len(jobs))
    jobs = jobs[k::n]
    if a.limit:
        jobs = jobs[:a.limit]
    REC, cnt = {}, dict(groups=0, empty=0, errors=0, analog_leak=0, c1_extra_rows=0, readd_rows=0, drop_rows=0, c1_left0=0)
    t1 = time.time()
    for qi, (q, lane, mid, g, tr) in enumerate(jobs):
        g = g.reset_index(drop=True)
        nm = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values)
        nms = nm[np.isfinite(nm)]
        if not len(nms):
            cnt['empty'] += 1; continue
        target = float(np.median(nms))
        spectra = PR100.spectra_of(g, chem, np)
        msk = np.zeros(len(L.sid), bool)
        if tr == 'lane':
            msk = None
        elif tr is None:                                # J の模擬 (p100_rows --jc1 と同じ)
            msk[z['jrows']] = True
            xr, xl = READD.get(mid, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
            assert (L.lib[xr] == xl).all(), (mid, 'readd の行と Library の食い違い')
            msk[xr] = False
            assert msk[g.spectrum_id.values.astype(np.int64)].all(), (mid, '問いの spectrum が隠れていない')
            cnt['readd_rows'] += int(len(xr))
        else:
            cnt['drop_rows'] += int(tr['drop'] != '')
            assert (tr['sid'] in tr['hide_sids']) if tr['drop'] == '' else set(tr['rsids']) <= set(tr['hide_sids']), mid
            rr = np.concatenate([sid_rows(x) for x in tr['hide_sids']])
            assert len(rr) and set(g.spectrum_id.astype(np.int64)) <= set(rr.tolist()), (mid, 'query の行が正解の構造の行に無い')
            if lane == 'h':
                msk[rr] = True
            else:
                msk[rr[np.isin(L.lib[rr], tr['libs'])]] = True
                cnt['c1_left0'] += int(msk[rr].sum() == len(rr))
                if mid in C1X:
                    xr, xl, xn = C1X[mid]
                    assert (L.lib[xr] == xl).all() and not np.isin(L.lib[xr[~xn]], tr['libs']).any(), (mid, 'K1 の行と Library の食い違い')
                    msk[xr] = True
                    cnt['c1_extra_rows'] += int(len(xr))
        ts = time.time()
        try:
            EXC['m'] = msk
            ns['mid'] = q
            ns['_Q102'].set_query(g.iloc[:16])
            C, X, F, names, info = ns['_v102_run'](spectra, target)
            EXC['m'] = None
            an = set(int(x[0]) for x in (E._last_an or []))
            leak = bool(isinstance(tr, dict) and lane == 'h' and an & set(tr['hide_sids']))
            cnt['analog_leak'] += int(leak)
            if len(C.pid) == 0:
                cnt['empty'] += 1; continue
            M = np.concatenate([X, F], 1).astype(np.float32)
            REC[q] = dict(M=M, ok=ns['P128']['ok'][q], key=list(C.key), smiles=list(C.smiles), pid=np.asarray(C.pid, np.int64), train_sid=np.asarray(C.train_sid, np.int64),
                          lib_max=float(info.get('lib_max', 0.0)), secs=round(time.time() - ts, 2), an_leak=leak)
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
    meta = dict(set=a.set, chunk=a.chunk, parts=parts, n_jobs=len(jobs), cnt=cnt, cols=cols, rk_feats=list(ns['RK_FEATS']), stats=dict(INJ.stats),
                nb=NB, nb_sha=R.hashlib.sha256(open(NB, 'rb').read()).hexdigest() if hasattr(R, 'hashlib') else None,
                setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1))
    pickle.dump(dict(rec=REC, meta=meta), open(outp + '.tmp', 'wb'))
    os.replace(outp + '.tmp', outp)
    log('DONE', json.dumps({k_: v for k_, v in meta.items() if k_ not in ('cols', 'rk_feats')}))


if __name__ == '__main__':
    main()
