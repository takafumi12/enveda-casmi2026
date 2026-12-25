"""PROP-092 段 1: 提出物そのもの (data/processed/kaggle_push/casmi26-p092-src/casmi26-p092.ipynb) のセルの文字列で回す offline smoke。

stage engine (GPU、.venv_fwd): 提出 NB の cell 3・6・14・15 (fe_D を読まない V1FE + _p92_fill)・17 (base list)・[p092] HEALTH を
  手元の /kaggle/input の写しで exec (p092_probe と同じ置き方。主 rdkit の pip と spec cache の作成だけ飛ばす)。全分子の 60 本と P92 を保存。
  --inject で故障注入 (先頭 3 分子、どれも assert で止まるはず):
    fe_D_assert  = cell 15 の fe_D の除外を外す (fe_D を読んでしまう) → cell 15 の assert
    fe_D_bypass  = fe_D の除外と cell 15 の assert の両方を外す → _p92_fill の assert (cell 17 の try が飲む) → [p092] HEALTH が落ちる
    zero_fill    = _p92_fill が 3 列を 0 で足す → [p092] HEALTH (n_const・n_neq) が落ちる
    no_fill      = rank_score から _p92_fill を外す → 元の miss の assert (cell 17 の try が飲む) → [p092] HEALTH が落ちる
stage compare (CPU、.venv): ① 60 本が起案の probe の ab 腕 (保存した特徴に ranker を当て直した list) と一致する割合
  ② 本線 (probe の base) との 1 位一致 (metric key) を起案の値 (全 0.888 / MB116 0.983 / E180 400 0.86) と照合
  ③ PCL の健全性セル (cell 12) を private の写しで → [p084] PCL_OK・pcl_private_copy true。故障注入: 公開版の path・2 組・sha256 違い → 止まる
出力: data/processed/p092/smoke/ (git 外) と experiments/evidence/p092-s1/smoke.json
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python <this> --stage engine --panel mb116 [--inject X]
  scripts/run_limited.sh --cores 8 .venv/bin/python <this> --stage compare
"""
import argparse, contextlib, glob, io, json, os, pickle, shutil, sys, tempfile, time, types

MAIN = '/path/to/enveda'
HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p092_probe as PB  # noqa: E402

NB = os.path.join(MAIN, 'data/processed/kaggle_push/casmi26-p092-src/casmi26-p092.ipynb')
OUT = os.path.join(MAIN, 'data/processed/p092/smoke')
EV = os.path.join(WT, 'experiments/evidence/p092-s1')
LOG_E2 = os.path.join(MAIN, 'data/processed/p084/e2/pcl/mb116/eng_runner.log')
PCL_LOCAL = os.path.join(MAIN, 'data/processed/kaggle_assets/casmi26-pcl')
ASSET = os.path.join(MAIN, 'data/processed/kaggle_assets/casmi26-p071-assets')
HEADS = ('# CASMI26 v4n', '# SMOKE switch', '# v1 engine code', '# v1 engine exactly', '# all molecules -> base lists',
         '# [PROP-092 追加] fe_D を外した engine 1 の健全性')
INJ = {
    'fe_D_assert': [("if m['file'] != 'fe_D.pt'", "if True")],
    'fe_D_bypass': [("if m['file'] != 'fe_D.pt'", "if True"),
                    ("assert [os.path.basename(p) for p in _FE92] == ['fe_A.pt', 'fe_B.pt'], f'[p092] engine 1 の FP bank が fe_A・fe_B でない: {_FE92}'\n", "")],
    'zero_fill': [("    A = np.stack([np.asarray(add[f], np.float64) for f in _D92], 1).astype(X.dtype)\n",
                   "    A = np.zeros((len(X), 3), X.dtype)\n")],
    'no_fill': [("    X, names = _p92_fill(X, names)   # [PROP-092] fe_D 由来の 3 列を足す。下の miss の assert (0 埋めの禁止) はそのまま\n", "")],
}


def code_cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cs, h):
    i = [k for k, c in enumerate(cs) if c.startswith(h)]
    assert len(i) == 1, (h, i)
    return i[0]


def stage_engine(a):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import pandas as pd
    tag = 'commit' if a.commit else (a.inject or 'ok')
    od = os.path.join(OUT, a.panel); os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'{tag}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    wk = PB.setup(os.path.join(od, f'kroot_{tag}'), a.panel)
    if a.commit:   # commit の形: 可視 test (data/raw、train の抜粋) を競技データとして置き、RERUN を立てない → cell 6 が先頭 12 分子に絞る (配線の確認だけ、統計は取らない)
        _cl = os.path.join(os.path.dirname(wk), 'input', PB.COMP_NAME)
        os.remove(_cl); os.symlink(os.path.join(MAIN, 'data/raw'), _cl)
    te = pd.read_parquet(os.path.join(MAIN, 'data/processed/p033/panels', a.panel, 'test.parquet'), columns=['molecule_id'])
    mids = list(dict.fromkeys(te.molecule_id.astype(str)))
    only = mids[:3] if a.inject else (mids[:a.n] if a.n else mids)
    cs = code_cells()
    c3, c6, c14, c15, c17, h92 = [cs[one(cs, h)] for h in HEADS]
    assert one(cs, HEADS[5]) == one(cs, HEADS[4]) + 1, '健全性セルが cell 17 の直後に無い'
    c3 = PB.sub(c3, PB.C3_PIP, PB.C3_PIP_NEW); c14 = PB.sub(c14, PB.C14_BUILD, PB.C14_BUILD_NEW)
    if not a.commit:
      c17 = PB.sub(c17, "mols = list(te.groupby('molecule_id', sort=False))",
                 "mols = [x for x in te.groupby('molecule_id', sort=False) if x[0] in P92_ONLY]")
    for old, new in INJ.get(a.inject, []):
        c15 = PB.sub(c15, old, new)
    kp = os.path.dirname(wk) + '/'
    c3, c6, c14, c15, c17, h92 = [c.replace('/kaggle/', kp) for c in (c3, c6, c14, c15, c17, h92)]
    if a.commit:
        os.environ.pop('KAGGLE_IS_COMPETITION_RERUN', None)
    else:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'P92_SPEC': PB.SPEC_FILES, 'P92_ONLY': set(only)}
    res = dict(panel=a.panel, inject=tag, n_mol=len(only), stage=None, error=None)
    t0 = time.time()
    try:
        for nm, s in (('c3', c3), ('c6', c6), ('c14', c14), ('c15', c15), ('c17', c17), ('h92', h92)):
            res['stage'] = nm
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(s, f'p092s:{nm}', 'exec'), ns)
            out = buf.getvalue()
            if nm in ('c17', 'h92'):
                res[f'out_{nm}'] = out[-3000:]
        res['stage'] = 'done'
    except AssertionError as e:
        res['error'] = f'AssertionError: {str(e)[:400]}'
    res['secs'] = round(time.time() - t0, 1)
    res['P92'] = {k: v for k, v in (ns.get('P92') or {}).items()}
    res['health_ok'] = '[p092] HEALTH_OK' in res.get('out_h92', '')
    if res['stage'] == 'done':
        B = ns['BASE']
        res['base'] = {m: dict(smis=list(B[m][0]), keys=list(B[m][1])) for m in (B if a.commit else only)}
        res.update(is_rerun=bool(ns.get('IS_RERUN')), len_BASE=len(B), n_te_mol=int(ns['te'].molecule_id.nunique()), n_err=int(ns['n_err']),
                   n_sample_rows=int(len(pd.read_csv(os.path.join(MAIN, 'data/raw/sample_submission.csv')))))
    pickle.dump(res, open(outp, 'wb'))
    print('[p092 smoke engine]', json.dumps({k: v for k, v in res.items() if k not in ('base', 'out_c17')}, ensure_ascii=False, default=str)[:2000], flush=True)


def pcl_case(cell, wd, dirs, log_text):
    import numpy as np, pandas as pd
    inp = os.path.join(wd, 'input'); shutil.rmtree(inp, ignore_errors=True); os.makedirs(inp)
    for n, d in dirs.items():
        os.makedirs(os.path.dirname(os.path.join(inp, n)), exist_ok=True)
        os.symlink(d, os.path.join(inp, n))
    code = cell.replace('/kaggle/input', inp)
    pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO']}).to_csv(os.path.join(wd, 'submission.csv'), index=False)
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, IS_RERUN=True, rr=types.SimpleNamespace(stdout=log_text))
    cwd = os.getcwd(); os.chdir(wd)
    try:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, 'pcl', 'exec'), ns)
            err = None
        except AssertionError as e:
            err = str(e)[:300]
        return dict(raised=err is not None, msg=err, submission_csv_exists=os.path.exists('submission.csv'),
                    pcl_ok='[p084] PCL_OK' in buf.getvalue(), P84=ns.get('P84'))
    finally:
        os.chdir(cwd)


def stage_compare(a):
    import numpy as np, pandas as pd, lightgbm as lgb
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    PB.np = np
    os.makedirs(EV, exist_ok=True)
    res = dict(nb=NB, nb_sha=__import__('hashlib').sha256(open(NB, 'rb').read()).hexdigest(), engine={}, inject={}, pcl={})
    # ① ② engine
    V4MOD = os.path.join(ASSET, 'casmi26-v4b-models')
    RK = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))
    feats = list(RK['features']); Bs = [lgb.Booster(model_str=s) for s in RK['boosters']]
    pop = np.load(sorted(glob.glob(os.path.join(ASSET, '**', 'pool_lsid.npy'), recursive=True), key=len)[0]).astype(np.float64) + \
        np.load(sorted(glob.glob(os.path.join(ASSET, '**', 'pool_lpmid.npy'), recursive=True), key=len)[0]).astype(np.float64)
    kc = {}
    def mk(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]
    tot = dict(n=0, same_ab=0, top1_same_base=0, top1_same_ab=0)
    for panel in PB.PANELS:
        r = pickle.load(open(os.path.join(OUT, panel, 'ok.pkl'), 'rb'))
        assert r['stage'] == 'done' and r['health_ok'], (panel, r.get('error'), r.get('out_h92', '')[-500:])
        d = pickle.load(open(os.path.join(PB.OUT, panel, 'c0of1.pkl'), 'rb'))
        cols = d['meta']['cols']
        n = same = t1b = t1ab = 0
        diff = []
        for m, b in r['base'].items():
            rec = d['rec'][m]
            X = PB.fill(rec['M'], cols, 'ab', None)
            sc = np.mean([bb.predict(np.ascontiguousarray(X[:, :len(feats)], dtype=np.float32), num_threads=4) for bb in Bs], axis=0)
            ab = [rec['smiles'][i] for i in PB.order_list(sc, rec, pop)]
            base = d['base'][m]['smis']
            n += 1; same += int(ab == b['smis'])
            if ab != b['smis']:
                diff.append(m)
            t1b += int(bool(b['smis']) and bool(base) and mk(b['smis'][0]) == mk(base[0]))
            t1ab += int(bool(b['smis']) and bool(ab) and mk(b['smis'][0]) == mk(ab[0]))
        res['engine'][panel] = dict(n=n, list60_same_as_probe_ab=same / n, n_diff=len(diff), top1_same_as_base=t1b / n,
                                    top1_same_as_probe_ab=t1ab / n, P92=r['P92'], secs=r['secs'])
        for k_, v_ in (('n', n), ('same_ab', same), ('top1_same_base', t1b), ('top1_same_ab', t1ab)):
            tot[k_] += v_
        print('[p092 smoke compare]', panel, json.dumps(res['engine'][panel], default=str), flush=True)
    res['engine']['all'] = dict(n=tot['n'], list60_same_as_probe_ab=tot['same_ab'] / tot['n'], top1_same_as_base=tot['top1_same_base'] / tot['n'],
                                top1_same_as_probe_ab=tot['top1_same_ab'] / tot['n'],
                                prep_reference=dict(all=0.888, mb116=0.983, e180_400=0.86))
    for f in sorted(glob.glob(os.path.join(OUT, '*', '*.pkl'))):
        if os.path.basename(f) == 'ok.pkl':
            continue
        r = pickle.load(open(f, 'rb'))
        if os.path.basename(f) == 'commit.pkl':   # commit の形 (可視 test、RERUN なし、te 12・sample 400)
            res['commit_shape'] = {k: r.get(k) for k in ('stage', 'error', 'health_ok', 'is_rerun', 'len_BASE', 'n_te_mol', 'n_err', 'n_sample_rows', 'P92')}
            continue
        res['inject'][r['inject']] = dict(panel=r['panel'], stage=r['stage'], error=r['error'], health_ok=r['health_ok'],
                                          stopped=(r['error'] is not None and not r['health_ok']), P92=r['P92'])
    # ③ PCL
    cs = code_cells()
    cell = cs[one(cs, '# [PROP-084 追加] PubChemLite')]
    log = open(LOG_E2).read()
    wd = tempfile.mkdtemp(prefix='p092_pcl_')
    priv = 'datasets/kanekotakafumi/casmi26-pcl'
    pub = 'datasets/franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints'
    assets = {'datasets/kanekotakafumi/casmi26-p071-assets': ASSET}
    res['pcl']['ok'] = pcl_case(cell, wd, dict(assets, **{priv: PCL_LOCAL}), log)
    tp = os.path.join(wd, 'tamper'); os.makedirs(tp)
    for nn in ('pubchemlite_fp.npy', 'pubchemlite_meta.pkl', 'MANIFEST.json'):
        os.symlink(os.path.join(PCL_LOCAL, nn), os.path.join(tp, nn))
    mm = np.load(os.path.join(PCL_LOCAL, 'pubchemlite_mass.npy')); mm[0] += 1e-3; np.save(os.path.join(tp, 'pubchemlite_mass.npy'), mm)
    for name, dirs in (('public_copy', dict(assets, **{pub: PCL_LOCAL})),
                       ('two_copies', dict(assets, **{priv: PCL_LOCAL, pub: PCL_LOCAL})),
                       ('sha_mismatch', dict(assets, **{priv: tp}))):
        res['pcl'][name] = pcl_case(cell, wd, dirs, log)
    for k_, v_ in res['pcl'].items():
        print('[p092 smoke pcl]', k_, json.dumps({kk: vv for kk, vv in v_.items() if kk != 'P84'}, ensure_ascii=False), flush=True)
    ok = res['pcl']['ok']
    res['checks'] = dict(
        engine_parity=res['engine']['all']['list60_same_as_probe_ab'] >= 0.995,
        top1_vs_prep=abs(res['engine']['all']['top1_same_as_base'] - 0.888) <= 0.01,
        health_ok_both=all(res['engine'][p]['P92'].get('n_call', 0) > 0 for p in PB.PANELS),
        inject_all_stopped=set(res['inject']) == set(INJ) and all(v['stopped'] for v in res['inject'].values()),
        pcl_ok=ok['pcl_ok'] and not ok['raised'] and bool((ok['P84'] or {}).get('pcl_private_copy')),
        pcl_inject_stopped=all(res['pcl'][k]['raised'] and not res['pcl'][k]['submission_csv_exists'] for k in ('public_copy', 'two_copies', 'sha_mismatch')),
        commit_shape_ok=bool((res.get('commit_shape') or {}).get('health_ok')) and (res.get('commit_shape') or {}).get('is_rerun') is False)
    res['SMOKE_OK'] = all(res['checks'].values())
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p092 smoke]', 'SMOKE_OK' if res['SMOKE_OK'] else 'SMOKE_FAIL', json.dumps(res['checks']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['engine', 'compare'])
    ap.add_argument('--panel', choices=PB.PANELS)
    ap.add_argument('--inject', choices=sorted(INJ), default='')
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--commit', action='store_true')
    a = ap.parse_args()
    {'engine': stage_engine, 'compare': stage_compare}[a.stage](a)
