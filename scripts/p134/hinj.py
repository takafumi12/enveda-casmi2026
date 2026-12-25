"""PROP-134 段 2 (f): δ の e1 の注入の特徴 (211 列) を up1 で、H・EV1・守りの全 set に (.venv_fwd、GPU)。

p128_h・p130_h と同じ 1 つの注入の器 (p128/nb/p128_e1.ipynb の cell 0〜11、comp = p033/panels/mb116 = library は全 train) を
上流の部品だけ up1 (Q 4 本・own D・fragnet = scripts/p134/hfeat.py の parts_of('up1')、sha を照合) にして回す。p128_h.py は変えない。
候補 = p134/cands/<set>.parquet (scripts/p134/delta_tab.py --stage cands = p134/feat120 の行の順、set のモード、生成なし)。

隠し方 (司令の判断 11-08: up1 の除きを注入の library にも当てる。p117_feat --up1 の lib_exJ と同じ集合):
  全 set 共通 UP1 = roles_v1 の spectra.excl ≠ '' の行 (121,666 行、構造ごと・問いだけの問いと写し)
  h      : H の class 2 = UP1 ∪ 正解の構造の library の行 (p128_h の h の規則、queries_v1 の hide_sids)
  h_c1   : H の class 1 = UP1 から正解の構造の行を一旦戻し (p117 の readd と同じ型)、p128_h の h_c1 の規則
           (問いの library の正解の行 + p122 R95・p123 R95x の写しの行) で隠し直す
  ev1    : UP1 (C1 = 問いと写しの行、C2 = 構造の全行が UP1 に入ることを meta の hide_rows で assert)
  mm2a_0〜2・mb32・e180_400・e180_rest1172 (守り): UP1 だけ (問いは train の外。MM2-A の写しは UP1 の copy)
  どの set も問いの spectrum の行 (train の行なら) が隠れていることを assert。analog_leak = 当たった類似の sid が行の全部を隠した構造 (h は正解の構造も) に居る数 = 0 を assert
出力: data/processed/p134/hfeat/<set>_up1[_tag]/c<k>of<n>.pkl (p128_h と同じ形: rec[qid] = dict(M, ok, key, ...)、meta)。p128 の dir は触らない
usage:
  P128_MODE=set CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p134/hinj.py \
     --set ev1 --chunk 0/2 [--limit 5 --tag smoke]
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, HERE)
import p128_h as H8  # noqa: E402
import hfeat as HF  # noqa: E402

R, PR100, PR = H8.R, H8.PR100, H8.PR
# PROP-133: env P134H_DIR (PR からの相対) で候補と出力の置き場を差し替える (scripts/p133/redirect.env、既定は p134 のまま)
OUT = os.path.join(PR, os.environ.get('P134H_DIR', 'p134'), 'hfeat')
CANDS = os.path.join(PR, os.environ.get('P134H_DIR', 'p134'), 'cands')
RV = os.path.join(PR, 'splits/roles_v1')
GUARDS = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172')
SETS = ('h', 'ev1') + GUARDS + ('hx',)
TSHIFT = float(os.environ.get('P133_TSHIFT_PPM', '0'))   # PROP-133 K5 (c) の試しだけ。既定 0 = 変えない


def log(*a):
    print('[p134 hinj]', *a, flush=True)


def test_of(s):
    if s == 'h':
        return os.path.join(PR100.QPANELS['h'], 'test.parquet')
    if s == 'hx':
        return os.path.join(PR, 'p133/hx/panel/test.parquet')
    if s in ('ev1', 'e180_rest1172'):
        return os.path.join(PR, 'p134/panels', s, 'test.parquet')
    return os.path.join(H8.lane_comp(s), 'test.parquet')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=SETS)
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--mode', default='set', choices=['set', 'identity'],
                    help='identity = engine 1 自身の窓 (pool の窓 + 生成、段 3 (a) 案 (i))。出力は <set>_up1_e1w[_tag]')
    a = ap.parse_args()
    assert os.environ.get('P128_MODE') == a.mode, f'P128_MODE={a.mode} で回す'
    cands = os.path.join(CANDS, a.set + '.parquet')
    assert os.path.exists(cands), cands
    os.environ['P128_CANDS'] = cands
    k, n = map(int, a.chunk.split('/'))
    od = os.path.join(OUT, a.set + '_up1' + ('_e1w' if a.mode == 'identity' else '') + (('_' + a.tag) if a.tag else ''))
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    P = HF.parts_of('up1')
    hj_parts, hj_check = HF.make_hj_parts(P), HF.make_hj_check(P)
    kroot, wk = R.setup(os.path.join(od, f'work_c{k}of{n}'), H8.COMP, {})
    cells = hj_parts(R.patched(R.code_cells(H8.NB), kroot))
    last = R.one(cells, H8.LAST_CELL)
    assert last == 11 and cells[last + 1].startswith('# all molecules -> base lists'), last
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'In': []}
    t0 = time.time()
    for i, c in enumerate(cells[:last + 1]):
        exec(compile(c, f'p134nb:{i}', 'exec'), ns)
    import numpy as np, pandas as pd
    E, L, chem = ns['E'], ns['L'], ns['chem']
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda' and ns['P128_MODE'] == a.mode, (ns['IS_RERUN'], ns['dev'])
    m0 = pd.read_parquet(os.path.join(H8.SPEC_FULL, 'spec_meta.parquet'))
    m1_ = pd.read_parquet(os.path.join(wk, 'work', 'spec_meta.parquet'))
    assert len(m0) == len(m1_) == len(L.sid) and all(m0[c].equals(m1_[c]) for c in m0.columns) and (m0.sid.values == L.sid).all(), 'spec cache が p100_rows の物と違う'
    parts = hj_check(ns)
    log('NB cell 0-11 ok', round(time.time() - t0, 1), 's、library', len(L.sid), 'parts', parts['name'])
    # ---- up1 の除き (library の行 = train の行 = roles_v1 の spectra の row、library の符号が 1 対 1 であることで行の対応を確かめる)
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'library', 'excl'])
    assert len(sp) == len(L.sid) and (sp.row.values == np.arange(len(sp))).all(), ('library の行 = train の行でない', len(sp), len(L.sid))
    ct = pd.crosstab(np.asarray(L.lib), sp.library.values).astype(bool)
    assert (ct.sum(1) == 1).all() and (ct.sum(0) == 1).all(), 'library の符号と台帳の library が 1 対 1 でない (行の対応が崩れている)'
    UP1 = sp.excl.values != ''
    assert int(UP1.sum()) == 121666, int(UP1.sum())
    # 類似の漏れの検査の集合: 行が全部 UP1 で隠れる構造の sid (= 構造ごとに外した構造)。_last_an の x[0] は sid (p100_rows・p128_h と同じ)
    _hid = pd.DataFrame(dict(sid=np.asarray(L.sid), h=UP1)).groupby('sid').h.all()
    FULL = set(_hid.index[_hid.values].astype(int).tolist())
    from casmi.engine import FEATURES as F1
    import v1engine  # noqa: F401
    POOLX = None
    if a.mode == 'identity':
        # 案 (i): engine 1 の窓も up1 の世界に。pool の train だけの行 (src == 1) で key が excl_keys の物を窓から落とす
        # (p117_feat --up1 の pool_dropJ と同じ式)。生成の除外の窓 (engine.run の win) にも同じく効く
        EK = set(pd.read_parquet(os.path.join(RV, 'excl_keys.parquet')).key.astype(str))
        Pl = E.pool
        POOLX = (Pl.src == 1) & np.isin(Pl.key.astype(str), list(EK))
        _w0 = Pl.window
        def _win(masses, *aw, **kw):
            c = _w0(masses, *aw, **kw)
            return c[~POOLX[c]] if len(c) else c
        Pl.window = _win
        cnt_pool_drop = int(POOLX.sum())
        log('identity: pool の train だけ ∩ excl_keys を窓から落とす', cnt_pool_drop, '/', len(Pl.key))
    EXC = {'m': None}
    _run0 = E.run

    def _run(spectra, target, **kw):
        assert not kw, kw
        return _run0(spectra, target, exclude=EXC['m'])
    E.run = _run
    o = np.argsort(L.sid, kind='stable'); ss = L.sid[o]
    sid_rows = lambda s: o[np.searchsorted(ss, s, 'left'):np.searchsorted(ss, s, 'right')]
    te = pd.read_parquet(test_of(a.set)); te['molecule_id'] = te.molecule_id.astype(str)
    G = dict(list(te.groupby('molecule_id', sort=False)))
    CT = pd.read_parquet(cands, columns=['molecule_id'])
    qids = list(dict.fromkeys(CT.molecule_id.astype(str)))
    cnt = dict(groups=0, empty=0, errors=0, analog_leak=0, hidden_rows=0, c1_extra_rows=0, c1_readd_rows=0, drop_rows=0, c1_left0=0, q_in_train=0)
    jobs = []
    if a.set == 'h':
        Q = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); Q = Q[Q.panel == 'h']; Q['molecule_id'] = Q.molecule_id.astype(str)
        QT = Q.set_index('molecule_id')
        C1X = H8.c1x_table(pd, np)
        MK = pd.read_parquet(H8.MK_CACHE); sid_mk = dict(zip(MK.sid.astype(int), MK.mkey))
        mk2sids = MK.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
        for q in qids:
            lane, mid = q.split(':', 1)
            assert lane in ('h', 'h_c1'), q
            r = QT.loc[mid]
            hs = [int(x) for x in r.hide_sids]
            if r['drop'] != '':                       # p128_h と同じ (multi_sid・no_pool の問いの隠す集合を作る)
                assert not hs and r['drop'] in ('multi_sid', 'no_pool'), (mid, r['drop'], len(hs))
                rs = set(L.sid[np.asarray(r.rows, np.int64)].tolist())
                assert all(sid_mk[x] in set(r.truth_keys) for x in rs), (mid, '問いの行の sid の key が正解と違う')
                hs = sorted(rs | {x for kk in r.truth_keys for x in mk2sids.get(kk, [])})
            jobs.append((q, lane, G[mid], dict(sid=int(r.sid), rsids=sorted(set(L.sid[np.asarray(r.rows, np.int64)].tolist())), libs=list(r.libs),
                                               hide_sids=hs, drop=r['drop'], mid=mid)))
    elif a.set == 'ev1':
        M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
        HR = {m: np.asarray(h, np.int64) for m, h in zip(M.molecule_id, M.hide_rows)}
        for q in qids:
            hr = HR[q]
            assert len(hr) and UP1[hr].all(), (q, 'EV1 の隠す行が UP1 に無い')
            jobs.append((q, 'ev1', G[q], None))
    elif a.set == 'hx':
        # PROP-133 の試す問い。p117_feat --up1 の lane hx と同じ隠し方:
        #   hide == 'h' (C2) : UP1 だけ。正解の構造の全行 (struct_rows) が UP1 に入ることを assert (構造ごとに外した)
        #   hide == 'h_c1' (C1): UP1 ∪ 正解の構造の全行を隠し、戻す参照 (readd_rows = 問いの library の外・写しでも問いでもない行、cap なし) だけ戻す
        HM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet')); HM['molecule_id'] = HM.molecule_id.astype(str)
        HT = HM.set_index('molecule_id')
        for q in qids:
            r = HT.loc[q]
            sr = np.asarray(r.struct_rows, np.int64); rr = np.asarray(r.readd_rows, np.int64)
            assert len(sr), (q, '構造の行が無い')
            if r.hide == 'h':
                assert UP1[sr].all() and not len(rr), (q, 'C2 の構造の行が UP1 に無い')
            else:
                assert r.hide == 'h_c1' and len(rr) and set(rr.tolist()) <= set(sr.tolist()), (q, 'C1 の戻す参照')
            jobs.append((q, 'hx', G[q], dict(hx=r.hide, struct_rows=sr, readd_rows=rr, sids=sorted(set(L.sid[sr].tolist())))))
    else:
        jobs = [(q, a.set, G[q], None) for q in qids]
    jobs = jobs[k::n]
    if a.limit:
        jobs = jobs[:a.limit]
    REC = {}
    t1 = time.time()
    for qi, (q, lane, g, tr) in enumerate(jobs):
        g = g.reset_index(drop=True)
        nm = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values)
        nms = nm[np.isfinite(nm)]
        if not len(nms):
            cnt['empty'] += 1; continue
        target = float(np.median(nms))
        if TSHIFT and a.set == 'hx':                  # PROP-133 K5 (c): 前駆体のずらし (ppm) で formula の 3 列が動くかを見る試しだけ (既定 0)
            target *= 1.0 + TSHIFT * 1e-6
        spectra = PR100.spectra_of(g, chem, np)
        msk = UP1.copy()
        if tr is not None and 'hx' in tr:             # PROP-133 hx
            if tr['hx'] == 'h_c1':
                msk[tr['struct_rows']] = True
                msk[tr['readd_rows']] = False
                cnt['c1_readd_rows'] += int(len(tr['readd_rows']))
                cnt['c1_left0'] += int(msk[tr['struct_rows']].all())
        elif tr is not None:                          # H
            cnt['drop_rows'] += int(tr['drop'] != '')
            assert (tr['sid'] in tr['hide_sids']) if tr['drop'] == '' else set(tr['rsids']) <= set(tr['hide_sids']), tr['mid']
            rr = np.concatenate([sid_rows(x) for x in tr['hide_sids']])
            assert len(rr) and set(g.spectrum_id.astype(np.int64)) <= set(rr.tolist()), (tr['mid'], 'query の行が正解の構造の行に無い')
            if lane == 'h':
                msk[rr] = True
            else:
                cnt['c1_readd_rows'] += int(msk[rr].sum())
                msk[rr] = False                       # up1 の除きから正解の構造の行を戻し (p117 の readd)、h_c1 の規則で隠し直す
                msk[rr[np.isin(L.lib[rr], tr['libs'])]] = True
                cnt['c1_left0'] += int(msk[rr].sum() == len(rr))
                if tr['mid'] in C1X:
                    xr, xl, xn = C1X[tr['mid']]
                    assert (L.lib[xr] == xl).all() and not np.isin(L.lib[xr[~xn]], tr['libs']).any(), (tr['mid'], 'K1 の行と Library の食い違い')
                    msk[xr] = True
                    cnt['c1_extra_rows'] += int(len(xr))
        if a.set in ('h', 'ev1', 'hx'):               # 問いの spectrum は train の行 → 隠れていること
            qr = g.spectrum_id.values.astype(np.int64)
            assert msk[qr].all(), (q, '問いの spectrum が隠れていない')
            cnt['q_in_train'] += 1
        cnt['hidden_rows'] += int(msk.sum())
        ts = time.time()
        try:
            EXC['m'] = msk
            ns['mid'] = q
            ns['_Q102'].set_query(g.iloc[:16])
            C, X, F, names, info = ns['_v102_run'](spectra, target)
            EXC['m'] = None
            an = set(int(x[0]) for x in (E._last_an or []))
            if tr is not None and 'hx' in tr:         # hx: C1 は正解の構造の参照を戻すので正解の sid は漏れに数えない、C2 は FULL (正解の構造も入る)
                bad = FULL - set(tr['sids']) if tr['hx'] == 'h_c1' else FULL
            else:
                bad = FULL - set(tr['hide_sids']) if (tr is not None and lane == 'h_c1') else FULL | set(tr['hide_sids'] if tr is not None else ())
            leak = bool(an & bad)
            cnt['analog_leak'] += int(leak)
            if len(C.pid) == 0:
                cnt['empty'] += 1; continue
            Mx = np.concatenate([X, F], 1).astype(np.float32)
            if a.mode == 'identity':
                # 窓の pool の pid (計算できた順) + 生成 (-1)。知名度は pool の pid で引く (capture の pid と同じ意味)
                wp = np.asarray(ns['P128']['pid'][q], np.int64)
                ng = len(C.pid) - len(wp)
                assert ng >= 0 and (POOLX[wp] == False).all(), (q, '窓の pid')  # noqa: E712
                REC[q] = dict(M=Mx, ok=None, key=list(C.key), smiles=list(C.smiles), pid=np.r_[wp, np.full(ng, -1, np.int64)], n_gen=int(ng),
                              train_sid=np.asarray(C.train_sid, np.int64), lib_max=float(info.get('lib_max', 0.0)), secs=round(time.time() - ts, 2), an_leak=leak)
            else:
                REC[q] = dict(M=Mx, ok=ns['P128']['ok'][q], key=list(C.key), smiles=list(C.smiles), pid=np.asarray(C.pid, np.int64),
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
                nb=H8.NB, up1_hidden=int(UP1.sum()), tshift_ppm=TSHIFT, mode=a.mode, pool_drop=int(POOLX.sum()) if POOLX is not None else None, setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1))
    pickle.dump(dict(rec=REC, meta=meta), open(outp + '.tmp', 'wb'))
    os.replace(outp + '.tmp', outp)
    log('DONE', json.dumps({k_: v for k_, v in meta.items() if k_ not in ('cols', 'rk_feats')}, default=str))


if __name__ == '__main__':
    main()
