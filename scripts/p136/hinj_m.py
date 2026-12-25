"""PROP-136 段 3 S3-1: R_m の engine 1 自身の窓 (pool の窓 + 生成) を EV1・H・守り 6 lane の問いに (scripts/p134/hinj.py --mode identity の R_m 版)。

経路の決め (11-12、18 人目): R_m の engine は V1FE (Ahmed の v1 engine + 族 5 つ)。p134 の hinj は p128 の NB の cell 0〜11 (O の engine) を
exec するので R_m の部品を通せない。候補は 2 つ:
  (a) 提出の NB (scripts/p136/make_nb.py の cell 15 `_e1_run`) と同じ online の経路 = V1FE.run (E.run の後に族を 1 つの process で計算)
  (b) R_m の模擬の問いの経路 = simulate_v1ctx.py (族なしの V で ctx を書く) → build_feats.py (ctx から族を offline で)
(a) を採る: NB (δ の NB の R_s・α_d の NB) が test の問いに当てる経路と同じで、隠しは E.run の exclude (simulate も同じ引数) で渡せ、
1 process で窓が閉じる (b は ctx の pickle と build_feats の 60 秒の待ちの 2 段で、問いの単位の再開も別に要る)。Ahmed は (a) と (b) の
一致を parity_v4.py で確かめている。ranker_m は (b) の特徴で学んだので、(a) の特徴に当てるのは NB と同じ使い方。

段:
  --stage jobs --set S (.venv_fwd、CPU): 問いと隠す行を hinj.py と同じ規則で作り data/processed/p136/hfeat_m/jobs/<S>.pkl に。
                隠す行は UP1 (roles_v1 の spectra.excl != '') との差 (on = 足す行・off = 戻す行) で持つ。類似の漏れの集合も
  --stage run --set S --chunk k/n [--bank a|b] [--limit N --tag smoke] (.venv_p136、GPU、cwd = tab_m の根):
                R_m の一式 (bank A_m の最後の EMA・view A_m・B_m・D_m・tab_m の表) の V1FE で問いを回す。pool の窓から
                train だけの行 (src == 1) ∩ excl_keys を落とす (hinj --mode identity と同じ式)。--bank b = bank を B_m に替えた版 (p136-repro (2) の a_ctl)
  --mode set (S3-3、21 人目): 候補 = δ の C の候補 (data/processed/p134/cands/<S>.parquet、p134 の hinj --mode set と同じ表) を
                src/c128/inject.py の Injector (O の注入の器そのもの) で engine に渡し、生成なしで R_m の列を作る。出力 <S>_up1_inj[_tag]
  --mode injid (S3-3 の前の確かめ): Injector の identity (元の窓を SMILES の経路で計算 + 生成はそのまま)。<S>_up1_e1w の pid の経路と
                列ごとに比べる (p128-k1b の型)。出力 <S>_up1_e1w_injid[_tag]
出力: data/processed/p136/hfeat_m/<S>_up1_e1w[_bkb][_tag]/c<k>of<n>.pkl (hinj の identity と同じ形: rec[qid] = dict(M, ok=None, key, smiles, pid,
      n_gen, train_sid, lib_max, secs, an_leak)、meta に cols = engine の FEATURES + 族の列・部品の sha256)
usage:
  .venv_fwd/bin/python scripts/p136/hinj_m.py --stage jobs --set ev1
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_p136/bin/python scripts/p136/hinj_m.py \
      --stage run --set ev1 --chunk 0/5 [--limit 5 --tag smoke]
"""
import argparse, hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P136 = os.path.join(PR, 'p136')
TAB = os.path.join(P136, 'tab_m')
OUT = os.path.join(P136, 'hfeat_m')
JOBS = os.path.join(OUT, 'jobs')
RV = os.path.join(PR, 'splits/roles_v1')
GUARDS = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172')
SETS = ('h', 'ev1') + GUARDS + ('hx', 'rm')
# PROP-147 段 0: lane hx (PROP-133 の HOLDX の問い) の隠し方は scripts/p134/hinj.py の hx の規則を移植。候補は p133/cands/hx.parquet、
# jobs と出力は data/processed/p147/hfeat_m/ (p136 の dir は触らない)。他の set の挙動は変えない
P147H = os.path.join(PR, 'p147/hfeat_m')
# PROP-147 段 3: lane rm (R_m の模擬の群、scripts/p147/rm_panel.py)。隠し方は hx と同じ (h = C2 は UP1 だけ、h_c1 = C1 は構造の全行を隠し readd_rows を戻す)。
# 根は env P147_RM_ROOT (既定 p147/rm、smoke は p147/rm/smoke)。候補 = <根>/cands/rm.parquet (delta_tab --stage cands)、jobs と出力 = <根>/hfeat_m
P147RM = os.path.join(PR, os.environ.get('P147_RM_ROOT', 'p147/rm'))
assert P147RM.startswith(os.path.join(PR, 'p147/rm')), P147RM


def cands_of(s):
    if s == 'rm':
        return os.path.join(P147RM, 'cands/rm.parquet')
    return os.path.join(PR, 'p133/cands/hx.parquet') if s == 'hx' else os.path.join(PR, 'p134/cands', s + '.parquet')


def out_of(s):
    return os.path.join(P147RM, 'hfeat_m') if s == 'rm' else (P147H if s == 'hx' else OUT)


def test_of_m(s, HJ):
    return os.path.join(P147RM, 'panel/test.parquet') if s == 'rm' else HJ.test_of(s)


def jobs_of(s):
    return os.path.join(out_of(s), 'jobs')
FAMS = ['derivation', 'frag2', 'analog_struct', 'model_views', 'fragnet']
RULE_S3 = os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/rules_s3.json')
# R_m の部品 (tab_m の根からの path) と p136-rule-s3 の e1_version の名
PARTS = {'bank_A_m': 'work/fpnet_a.pt', 'view_B_m': 'work/fpnet_b.pt', 'view_D_m': 'work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt',
         'fragnet_stageA': 'work/analysis/fe_v4/res/fragnet/stageA.npz', 'fragnet_stageB': 'work/analysis/fe_v4/res/fragnet/stageB.txt',
         'deriv_tables': 'work/analysis/fe_v4/res/derivation/prior_tables.pkl'}


def log(*a):
    print('[p136 hinj_m]', *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- jobs (.venv_fwd、hinj.py の問いと隠し方を写す)
def stage_jobs(s):
    sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
    import numpy as np, pandas as pd
    import p128_h as H8
    import hinj as HJ                                   # test_of だけ (hinj.py の main は呼ばない)
    os.makedirs(jobs_of(s), exist_ok=True)
    outp = os.path.join(jobs_of(s), f'{s}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    m0 = pd.read_parquet(os.path.join(H8.SPEC_FULL, 'spec_meta.parquet'), columns=['sid', 'lib'])
    Lsid, Llib = m0.sid.values.astype(np.int64), m0.lib.values.astype(np.int8)
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'library', 'excl'])
    assert len(sp) == len(Lsid) and (sp.row.values == np.arange(len(sp))).all()
    ct = pd.crosstab(Llib, sp.library.values).astype(bool)
    assert (ct.sum(1) == 1).all() and (ct.sum(0) == 1).all(), 'library の符号と台帳の library が 1 対 1 でない'
    UP1 = sp.excl.values != ''
    assert int(UP1.sum()) == 121666, int(UP1.sum())
    _hid = pd.DataFrame(dict(sid=Lsid, h=UP1)).groupby('sid').h.all()
    FULL = set(_hid.index[_hid.values].astype(int).tolist())
    o = np.argsort(Lsid, kind='stable'); ss = Lsid[o]
    sid_rows = lambda x: o[np.searchsorted(ss, x, 'left'):np.searchsorted(ss, x, 'right')]
    te = pd.read_parquet(test_of_m(s, HJ)); te['molecule_id'] = te.molecule_id.astype(str)
    G = dict(list(te.groupby('molecule_id', sort=False)))
    CT = pd.read_parquet(cands_of(s), columns=['molecule_id'])
    qids = list(dict.fromkeys(CT.molecule_id.astype(str)))
    cnt = dict(jobs=0, drop_rows=0, c1_extra_rows=0, c1_readd_rows=0, c1_left0=0, q_in_train=0)
    keep = ['spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'adduct', 'precursor_mz', 'collision_energy_ev']
    jobs = []
    if s == 'h':
        Q = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); Q = Q[Q.panel == 'h']; Q['molecule_id'] = Q.molecule_id.astype(str)
        QT = Q.set_index('molecule_id')
        C1X = H8.c1x_table(pd, np)
        MK = pd.read_parquet(H8.MK_CACHE); sid_mk = dict(zip(MK.sid.astype(int), MK.mkey))
        mk2sids = MK.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
    elif s == 'ev1':
        M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
        HR = {m: np.asarray(h, np.int64) for m, h in zip(M.molecule_id, M.hide_rows)}
    elif s in ('hx', 'rm'):
        HM = pd.read_parquet(os.path.join(P147RM, 'panel/meta.parquet') if s == 'rm' else os.path.join(PR, 'p133/hx/panel/meta.parquet')); HM['molecule_id'] = HM.molecule_id.astype(str)
        HT = HM.set_index('molecule_id')
        assert HT.index.is_unique
    for q in qids:
        lane = s
        g = G[q.split(':', 1)[1] if s == 'h' else q].reset_index(drop=True)
        msk = UP1.copy()
        bad = set(FULL)
        if s == 'h':
            lane, mid = q.split(':', 1)
            assert lane in ('h', 'h_c1'), q
            r = QT.loc[mid]
            hs = [int(x) for x in r.hide_sids]
            if r['drop'] != '':                       # hinj.py と同じ (multi_sid・no_pool の問いの隠す集合)
                assert not hs and r['drop'] in ('multi_sid', 'no_pool'), (mid, r['drop'], len(hs))
                rs = set(Lsid[np.asarray(r.rows, np.int64)].tolist())
                assert all(sid_mk[x] in set(r.truth_keys) for x in rs), (mid, '問いの行の sid の key が正解と違う')
                hs = sorted(rs | {x for kk in r.truth_keys for x in mk2sids.get(kk, [])})
            rsids = sorted(set(Lsid[np.asarray(r.rows, np.int64)].tolist()))
            cnt['drop_rows'] += int(r['drop'] != '')
            assert (int(r.sid) in hs) if r['drop'] == '' else set(rsids) <= set(hs), mid
            rr = np.concatenate([sid_rows(x) for x in hs])
            assert len(rr) and set(g.spectrum_id.astype(np.int64)) <= set(rr.tolist()), (mid, 'query の行が正解の構造の行に無い')
            if lane == 'h':
                msk[rr] = True
                bad = FULL | set(hs)
            else:
                cnt['c1_readd_rows'] += int(msk[rr].sum())
                msk[rr] = False
                msk[rr[np.isin(Llib[rr], list(r.libs))]] = True
                cnt['c1_left0'] += int(msk[rr].sum() == len(rr))
                if mid in C1X:
                    xr, xl, xn = C1X[mid]
                    assert (Llib[xr] == xl).all() and not np.isin(Llib[xr[~xn]], list(r.libs)).any(), (mid, 'K1 の行と Library の食い違い')
                    msk[xr] = True
                    cnt['c1_extra_rows'] += int(len(xr))
                bad = FULL - set(hs)
        elif s == 'ev1':
            hr = HR[q]
            assert len(hr) and UP1[hr].all(), (q, 'EV1 の隠す行が UP1 に無い')
        elif s in ('hx', 'rm'):
            # scripts/p134/hinj.py の hx (p117_feat --up1 の lane hx) と同じ:
            #   hide == 'h' (C2): UP1 だけ、正解の構造の全行 (struct_rows) が UP1 に入る。漏れの集合 = FULL
            #   hide == 'h_c1' (C1): UP1 ∪ 構造の全行を隠し readd_rows だけ戻す。漏れの集合 = FULL − 正解の構造の sid
            r = HT.loc[q]
            sr = np.asarray(r.struct_rows, np.int64); rr = np.asarray(r.readd_rows, np.int64)
            assert len(sr), (q, '構造の行が無い')
            if r.hide == 'h':
                assert UP1[sr].all() and not len(rr), (q, 'C2 の構造の行が UP1 に無い')
            else:
                assert r.hide == 'h_c1' and len(rr) and set(rr.tolist()) <= set(sr.tolist()), (q, 'C1 の戻す参照')
                msk[sr] = True
                msk[rr] = False
                cnt['c1_readd_rows'] += int(len(rr))
                cnt['c1_left0'] += int(msk[sr].all())
                bad = FULL - set(Lsid[sr].tolist())
        if s in ('h', 'ev1', 'hx', 'rm'):
            qr = g.spectrum_id.values.astype(np.int64)
            assert msk[qr].all(), (q, '問いの spectrum が隠れていない')
            cnt['q_in_train'] += 1
        on = np.flatnonzero(msk & ~UP1).astype(np.int64); off = np.flatnonzero(~msk & UP1).astype(np.int64)
        jobs.append(dict(q=q, lane=lane, g=g[keep].copy(), on=on, off=off, bad_add=sorted(bad - FULL), bad_rm=sorted(FULL - bad)))
        cnt['jobs'] += 1
    meta = dict(set=s, n=len(jobs), cnt=cnt, up1=int(UP1.sum()), full=len(FULL), sid_sha=hashlib.sha256(Lsid.tobytes()).hexdigest(),
                lib_sha=hashlib.sha256(Llib.tobytes()).hexdigest())
    pickle.dump(dict(jobs=jobs, meta=meta, up1=UP1, full=sorted(FULL)), open(outp + '.tmp', 'wb'), protocol=5)
    os.replace(outp + '.tmp', outp)
    log('jobs DONE', json.dumps(meta))


# ---------------------------------------------------------------- run (.venv_p136、GPU、Ahmed の v1 engine + 族)
def spectra_of(sub, np):
    """scripts/p100_rows.spectra_of と同じ (NB の cell 17 の spectrum の dict、行の順)"""
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                        prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                        ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out


# 器の identity control (11-12、司令の判断 (2)): R_s の α_d の一式 (smoke_a の casmi26-p136-rs と同じ file) を隠しなしで通し、
# smoke_a の e180_400 の base_keys.pkl と 1 位を比べる。tab は tab_s (library・pool・fe_v4 の code は tab_m と同じ)
RS_MAN = os.path.join(P136, 'smoke_a/e180_400/kroot/kaggle/input/casmi26-p136-rs/MANIFEST.json')
SKEW = os.path.join(P136, 'skew_s')                     # S3-5 の R_s の注入 (git 外、C の学習の器は読まない)
SKEW_SETS = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32')     # 問いの spectrum が train に無い lane (隠し無しの NB と同じ条件で比べられる)
PARTS_S = {'bank': os.path.join(P136, 'fpnet/fpnet_s_full.pt'), 'view_a': os.path.join(P136, 'fpnet/fpnet_s_a.pt'),
           'view_b': os.path.join(P136, 'fpnet/fpnet_s_b.pt'), 'view_d': os.path.join(P136, 'dreams/dreams_d_s.pt'),
           'fragnet_stageA': 'work/analysis/fe_v4/res/fragnet/stageA.npz', 'fragnet_stageB': 'work/analysis/fe_v4/res/fragnet/stageB.txt',
           'deriv_tables': 'work/analysis/fe_v4/res/derivation/prior_tables.pkl'}


P136D_NB = os.path.join(PR, 'kaggle_push/casmi26-p136d-src/casmi26-p136d.ipynb')   # QCtx・pubfp の写しの元 (δ_R の本番 NB)
FZ_SRC_SHA = [None]


def fzq_setup(np, pd, lane):
    """PROP-143: QCtx (NB の cell 15 の class を逐語で) を Q の 2 版で作る。pubfp は NB の cell 8 の P096_PUBFP (sha 照合)。
    instrument_type は jobs の g に無いので comp の test (p111/judge/comp/<lane>) から spectrum_id で引く"""
    import ast, re, tempfile, types
    nb = json.load(open(P136D_NB))
    c8, c15 = (''.join(nb['cells'][i]['source']) for i in (8, 15))
    vals = {}
    for n_ in ast.walk(ast.parse(c8)):
        if isinstance(n_, ast.Assign) and getattr(n_.targets[0], 'id', None) in ('P096_PUBFP', 'P096_Q_SHA'):
            vals[n_.targets[0].id] = ast.literal_eval(n_.value)
    assert hashlib.sha256(vals['P096_PUBFP'].encode()).hexdigest() == 'f590cc578d6ee438e092c30e0b9174fad6c1d399bc7be766a52d20cc7d014b35'
    m_ = re.search(r'^class QCtx:.*?(?=^class QBank:)', c15, re.S | re.M)
    assert m_, 'cell 15 に QCtx が無い'
    pf = os.path.join(tempfile.mkdtemp(prefix='p143_fzq_'), 'pubfp_q.py')
    open(pf, 'w').write(vals['P096_PUBFP'])
    qsrc = m_.group(0)
    assert qsrc.count("'/kaggle/working/pubfp_q.py'") == 1
    qsrc = qsrc.replace("'/kaggle/working/pubfp_q.py'", repr(pf))
    up1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-up/up1_outputs.json')))
    vers = {'up1': (os.path.join(PR, 'p134/q_up1'), 'all_q_up1', {f: up1['p134/q_up1/' + f] for f in
                    [f'fp_{v}_all_q_up1_s{s}_last.pt' for s in (7, 17) for v in ('single', 'merged')]}),
            'qfull': (os.path.realpath(os.path.join(PR, 'kaggle_assets/casmi26-p103-own')), 'all_qfull', vals['P096_Q_SHA'])}
    comp = pd.read_parquet(os.path.join(PR, 'p111/judge/comp', lane, 'test.parquet'), columns=['spectrum_id', 'instrument_type'])
    TQ = comp.set_index('spectrum_id').instrument_type
    assert TQ.index.is_unique
    out = {}
    for ver, (qd, stem, shas) in vers.items():
        for f, h in shas.items():
            assert sha(os.path.join(qd, f)) == h, (ver, f, 'Q の重みの sha256')
        ns = dict(os=os, np=np, NB_Q=10226, P096_Q_DIR=qd,
                  QNETS={s: (f'fp_single_{stem}_s{s}_last.pt', f'fp_merged_{stem}_s{s}_last.pt') for s in (7, 17)})
        exec(compile(qsrc, f'<QCtx {ver}>', 'exec'), ns)
        out[ver] = (ns['QCtx']('cuda'), TQ)
    src = open(os.path.join(ROOT, 'scripts/p143/fzq_src.py')).read()
    FZ_SRC_SHA[0] = hashlib.sha256(src.encode()).hexdigest()
    FZ = types.ModuleType('p143_fzq'); exec(compile(src, 'fzq_src.py', 'exec'), FZ.__dict__)
    log('fzq', {v: o[0].nets.keys().__len__() for v, o in out.items()}, 'src', FZ_SRC_SHA[0][:12])
    return out, {v: {} for v in out}, FZ


def stage_run(a):
    ident = a.ident == 's'
    TAB = os.path.join(P136, 'tab_s') if ident else globals()['TAB']
    # numba の cache は族の module 名 (fams.frag2) ごとに分ける: tab_m の __pycache__ には build_feats (top-level の frag2) の cache がある
    os.environ['NUMBA_CACHE_DIR'] = os.environ.get('P136_NUMBA_CACHE') or os.path.join(P136, 'numba_cache_hinj_m')   # venv ごとに分けるとき (20 人目)
    os.chdir(TAB)
    V1CODE = os.path.join(TAB, 'work/analysis/v1fe/code'); FE = os.path.join(TAB, 'work/analysis/fe_v4')
    sys.path.insert(0, V1CODE); sys.path.insert(1, FE)
    import casmi
    assert os.path.abspath(casmi.__file__).startswith(V1CODE), casmi.__file__
    import numpy as np, pandas as pd, torch
    from casmi import fpnet, chem
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.engine import Engine, EngineCfg, FEATURES as F1
    import v1engine
    assert torch.cuda.is_available()
    k, n = map(int, a.chunk.split('/'))
    sub = ('_bkb' if a.bank == 'b' else '') + (('_' + a.tag) if a.tag else '')
    assert not (ident and a.mode == 'injid'), 'R_s (--ident s) は window と set のモードだけ'
    assert not (ident and a.mode == 'set' and a.set not in SKEW_SETS), ('R_s の注入 (S3-5 の特徴のずれの検査) は隠しの要らない外部の lane だけ', a.set)
    stem = {'window': '_up1_e1w', 'set': '_up1_inj', 'injid': '_up1_e1w_injid'}[a.mode]
    if ident and a.mode == 'set':
        # S3-5 (24 人目): 提出用の R_s の列を C の候補に注入 (NB と同じ = 隠しなし・pool の落としなし)。論点 4: C の学習の器が読む dir に置かない
        od = os.path.join(SKEW, 'hfeat', f'{a.set}_inj_s{sub}')
    else:
        od = os.path.join(out_of(a.set), f'{a.set}_ident_s{sub}' if ident else f'{a.set}{stem}{sub}')
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    J = pickle.load(open(os.path.join(jobs_of(a.set), f'{a.set}.pkl'), 'rb'))
    UP1, FULL = J['up1'], set(J['full'])
    # 部品の sha256 = p136-rule-s3 の e1_version の R_m の集合
    if ident:
        man = json.load(open(RS_MAN))
        fz = {r: man['sha256'][rel] for r, rel in man['role'].items()}
        got = {r: sha(p) for r, p in PARTS_S.items()}
        for r, h in got.items():
            assert h == fz[r], (r, '部品の sha256 が casmi26-p136-rs の MANIFEST と違う', h, fz[r])
    else:
        fz = json.load(open(RULE_S3))['e1_version']['R_m']
        got = {r: sha(p) for r, p in PARTS.items()}
        for r, h in got.items():
            assert h == fz[r], (r, '部品の sha256 が p136-rule-s3 の凍結値と違う', h, fz[r])
    t0 = time.time()
    L = Library('work'); P = Pool('work')
    assert hashlib.sha256(L.sid.astype(np.int64).tobytes()).hexdigest() == J['meta']['sid_sha'], 'library の sid の並びが jobs と違う'
    assert hashlib.sha256(L.lib.astype(np.int8).tobytes()).hexdigest() == J['meta']['lib_sha'], 'library の lib の符号が jobs と違う'
    assert len(UP1) == len(L.sid)
    if not ident:
        rx = np.load('work/row_excl.npy')
        assert (rx == UP1).all(), 'tab_m の row_excl が roles_v1 の UP1 と違う'
    tfp = np.load('work/train_fp_sel.npy')
    if ident:
        bank_p = PARTS_S['bank']
        views = [PARTS_S['view_a'], PARTS_S['view_b'], PARTS_S['view_d']]
    else:
        bank_p = 'work/fpnet_a.pt' if a.bank == 'a' else 'work/fpnet_b.pt'
        views = [PARTS['bank_A_m'], PARTS['view_B_m'], PARTS['view_D_m']]
    bank = fpnet.ModelBank([bank_p], device='cuda')
    E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
    V = v1engine.V1FE(E, views, FAMS, device='cuda')
    fn, dv = V.mods['fragnet'], V.mods['derivation']
    assert os.path.realpath(fn.RES) == os.path.realpath(os.path.join(TAB, 'work/analysis/fe_v4/res/fragnet')), fn.RES
    assert os.path.realpath(dv.TABLES) == os.path.realpath(os.path.join(TAB, PARTS['deriv_tables'])), dv.TABLES
    if ident:
        assert sha(os.path.join(fn.RES, 'stageA.npz')) == fz['fragnet_stageA'] and sha(dv.TABLES) == fz['deriv_tables']
    # 案 (i) と同じ: pool の train だけの行 (src == 1) で key が excl_keys の物を窓から落とす (生成の除外の窓にも効く)
    EK = set(pd.read_parquet(os.path.join(RV, 'excl_keys.parquet')).key.astype(str))
    POOLX = (P.src == 1) & np.isin(P.key.astype(str), list(EK))
    if ident:
        POOLX[:] = False                                # identity control: 窓から落とさない (NB と同じ)
    _w0 = P.window

    def _win(*aw, **kw):
        c = _w0(*aw, **kw)
        return c[~POOLX[c]] if len(c) else c
    P.window = _win
    INJ, PC = None, None
    if a.mode != 'window':
        # O の注入の器 (src/c128/inject.py) をそのまま。E.candidates を差し替える (V1FE の後 = p128 の NB の cell 11 と同じ順)
        import importlib.util
        from casmi import frag as _frag, engine as _eng
        sp_ = importlib.util.spec_from_file_location('c128_inject', os.path.join(ROOT, 'src/c128/inject.py'))
        IM = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(IM)
        INJ = IM.Injector(E, chem, _frag, _eng, 'set' if a.mode == 'set' else 'identity')
        assert (E.cfg.generate is False) == (a.mode == 'set')
        if a.mode == 'set':
            cp = cands_of(a.set)
            CT = pd.read_parquet(cp, columns=['molecule_id', 'smiles']); CT['molecule_id'] = CT.molecule_id.astype(str)
            PC = {m: list(g.smiles) for m, g in CT.groupby('molecule_id', sort=False)}
            assert len(PC) == len(J['jobs']), ('候補の表と jobs の問いの数', len(PC), len(J['jobs']))
        log('注入の器', a.mode, 'pool の写像', len(INJ.k2sid))
    FZQ, FZST, FZ = None, None, None
    if a.fzq:
        # PROP-143 段 2 (skew M3): 族 22 列を Q (up1 = C が学んだ版・qfull = NB の版) の z で作り直す (scripts/p143/fzq_src.py = NB の上書きの式)
        assert ident and a.mode == 'set', '--fzq は R_s の注入 (--ident s --mode set) だけ'
        FZQ, FZST, FZ = fzq_setup(np, pd, a.set)
        E.bank = FZ.RecBank(E.bank)
        COL1 = {c: i for i, c in enumerate(F1)}
    log('engine ready', round(time.time() - t0, 1), 's、library', len(L.sid), 'pool', len(P.key), 'pool_drop', int(POOLX.sum()), 'bank', bank_p)
    jobs = J['jobs'][k::n]
    if a.limit:
        jobs = jobs[:a.limit]
    cnt = dict(groups=0, empty=0, errors=0, analog_leak=0, hidden_rows=0, q_in_train=0)
    REC = {}
    names0 = None
    t1 = time.time()
    for qi, jb in enumerate(jobs):
        q, g = jb['q'], jb['g'].reset_index(drop=True)
        nm = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values)
        nms = nm[np.isfinite(nm)]
        if not len(nms):
            cnt['empty'] += 1; continue
        target = float(np.median(nms))
        spectra = spectra_of(g, np)
        msk = UP1.copy(); msk[jb['on']] = True; msk[jb['off']] = False
        if ident:
            msk = np.zeros_like(UP1)                    # identity control: 隠しなし (NB の E.run(spectra, target) と同じ)
        if a.set in ('h', 'ev1', 'hx', 'rm') and not ident:
            assert msk[g.spectrum_id.values.astype(np.int64)].all(), (q, '問いの spectrum が隠れていない')
            cnt['q_in_train'] += 1
        cnt['hidden_rows'] += int(msk.sum())
        bad = (FULL | set(jb['bad_add'])) - set(jb['bad_rm'])
        ts = time.time()
        try:
            okq = None
            if a.mode == 'set':
                assert q in PC, (q, '候補の表に居ない問い')
                okq = INJ.set_query(PC[q])
            if FZQ is not None:
                E.bank.rec.clear()
            C, X, F, names, info = V.run(spectra, target) if ident else V.run(spectra, target, exclude=msk)
            an = set(int(x[0]) for x in (E._last_an or []))
            leak = bool(an & bad) and not ident
            cnt['analog_leak'] += int(leak)
            if len(C.pid) == 0:
                cnt['empty'] += 1; continue
            names0 = names0 or list(names)
            assert list(names) == names0
            pid = np.asarray(C.pid, np.int64)
            if a.mode == 'set':
                assert (pid == -1).all() and int(okq.sum()) == len(pid), (q, '注入の本数と候補の本数')
            elif a.mode == 'injid':
                wp_ = np.asarray(INJ.last_pid, np.int64); ng_ = len(pid) - len(wp_)
                assert ng_ >= 0 and (POOLX[wp_] == False).all(), (q, '窓の pid (injid)')  # noqa: E712
                pid = np.r_[wp_, np.full(ng_, -1, np.int64)]
            wp = pid[pid >= 0]
            assert (POOLX[wp] == False).all() and (pid[len(wp):] == -1).all(), (q, '窓の pid')  # noqa: E712
            if FZQ is not None:
                fzr, rb0 = {}, list(E.bank.rec)
                for ver, (ctx, TQ) in FZQ.items():
                    gq = g.iloc[:16].copy()
                    gq['instrument_type'] = TQ.reindex(gq.spectrum_id.values).values
                    assert gq.instrument_type.notna().all(), (q, 'comp の test に無い spectrum')
                    ctx.set_query(gq)
                    E.bank.rec[:] = rb0
                    X2 = FZ.apply(X, C, spectra, E.bank, ctx, COL1, FZST[ver])
                    fzr[ver] = X2[:, [COL1[c] for c in FZ.FZ_COLS]]
                E.bank.rec.clear()
            REC[q] = dict(M=np.concatenate([X, F], 1).astype(np.float32), ok=okq, key=list(C.key), smiles=list(C.smiles), pid=pid,
                          n_gen=int((pid < 0).sum()), train_sid=np.asarray(C.train_sid, np.int64), lib_max=float(info.get('lib_max', 0.0)),
                          secs=round(time.time() - ts, 2), an_leak=leak)
            if FZQ is not None:
                REC[q]['FZ'] = fzr
            cnt['groups'] += 1
        except Exception as e:
            cnt['errors'] += 1
            print('ERROR', q, repr(e), flush=True)
            if cnt['errors'] == 1:
                import traceback; traceback.print_exc()
            if cnt['errors'] > 20:
                raise
        if (qi + 1) % 25 == 0:
            log(f'{qi + 1}/{len(jobs)} {time.time() - t1:.0f}s groups {cnt["groups"]} ({(time.time() - t1) / (qi + 1):.2f}s/q)')
    assert cnt['groups'] > 0 and cnt['errors'] <= max(2, 0.01 * len(jobs)), cnt
    assert cnt['analog_leak'] == 0, cnt
    cols = list(F1) + list(names0)
    assert len(cols) == next(iter(REC.values()))['M'].shape[1]
    el = [cols.index(c) for c in ('el_c', 'el_n', 'el_o', 'el_sum', 'el_rank')]
    meta = dict(set=a.set, chunk=a.chunk, bank=a.bank, parts=dict(name=('R_s_set' if a.mode == 'set' else 'R_s_ident') if ident else 'R_m', sha=got, bank=bank_p), ident=ident, n_jobs=len(jobs), cnt=cnt, cols=cols,
                fams=FAMS, mode={'window': 'identity'}.get(a.mode, a.mode), inj_stats=dict(INJ.stats) if INJ else None, pool_drop=int(POOLX.sum()), up1_hidden=int(UP1.sum()),
                el_nonzero_groups=int(sum(np.abs(r['M'][:, el]).sum() > 0 for r in REC.values())),
                fzq=dict(cols=list(FZ.FZ_COLS), stats=FZST, src_sha=FZ_SRC_SHA[0]) if FZQ else None,
                setup_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1), rdkit=__import__('rdkit').__version__, torch=str(torch.__version__), python=sys.executable)
    pickle.dump(dict(rec=REC, meta=meta), open(outp + '.tmp', 'wb'))
    os.replace(outp + '.tmp', outp)
    log('DONE', json.dumps({k_: v for k_, v in meta.items() if k_ not in ('cols',)}, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['jobs', 'run'])
    ap.add_argument('--set', required=True, choices=SETS)
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--bank', default='a', choices=['a', 'b'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--ident', default='', choices=['', 's'])
    ap.add_argument('--mode', default='window', choices=['window', 'set', 'injid'])
    ap.add_argument('--fzq', action='store_true', help='PROP-143: 族 22 列を Q の up1・qfull で作り直して rec[q][FZ] に (--tag fzq と組む)')
    a = ap.parse_args()
    if a.stage == 'jobs':
        stage_jobs(a.set)
    else:
        stage_run(a)
