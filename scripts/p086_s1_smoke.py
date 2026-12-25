"""PROP-086 段 1 ②: 提出物そのもの (data/processed/kaggle_push/casmi26-p086-src/casmi26-p086.ipynb) のセルで、
(a) hidden の分岐: cell 18 後半 → cell 22 (+23・24・合意の健全性) → fraggap → cell 27 → XF → rank2 (+健全性) → stereo 除去 を IS_RERUN True で
    e180_400 に exec し、最終 (v4/c19/xf/post) が段 0 の P+ の再生と全分子で一致し、[p070]・[p086] HEALTH_OK を確かめる
(b) commit の分岐: cell 18 後半 → cell 22 → cell 23 → cell 24 (合成の陽性対照、合意の陽性を含む) → 合意の健全性 を IS_RERUN False で exec し、
    [p033] の assert・[p070]・[p086] HEALTH_OK を確かめる
合意の表は段 1 ① の engine 2 (2 回採点) の出力 data/processed/p086/e2/e2k25/e180_400/p086_agree.json (NB の /kaggle/working のパスを差し替える)。
出力: experiments/evidence/p086-s1/smoke.json
--base p084 (U7): 提出物 = data/processed/kaggle_push/casmi26-p086p84-src、入力 = p084 の土台 (engine 2 の list = p084、GL/ICE に p084 の追加)、
  合意の表 = data/processed/p086/e2p84/e2k25/e180_400/p086_agree.json、比べる相手 = data/processed/p086/replay_p084 の P+、出力 experiments/evidence/p086-u7/。
  XF の GL2 の被覆のセル (記録だけ) は合成の P62 で exec して行が出ることを確かめる
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p086_s1_smoke.py [--base p084] [--fault]
"""
import contextlib, copy, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p086-src/casmi26-p086.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p086-s1')
OUT = os.path.join(ROOT, 'data/processed/p086/s1_smoke')
PANEL = 'e180_400'
BASE = 'p084' if '--base' in sys.argv and sys.argv[sys.argv.index('--base') + 1] == 'p084' else 'p071'
if BASE == 'p084':
    NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p086p84-src/casmi26-p086.ipynb')
    EV = os.path.join(ROOT, 'experiments/evidence/p086-u7')
    OUT = os.path.join(ROOT, 'data/processed/p086/s1_smoke_p084')
E2D = 'data/processed/p086/e2/e2k25' if BASE == 'p071' else 'data/processed/p086/e2p84/e2k25'
RPD = 'data/processed/p086/replay' if BASE == 'p071' else 'data/processed/p086/replay_p084'


def inputs(P79, workers):
    """再生の入力。p084 の土台なら engine 2 の list と GL/ICE の追加を p086_replay.py --base p084 と同じに替える"""
    I = P79.build_inputs(PANEL, workers)
    if BASE == 'p084':
        import p071_replay as R71
        E84 = json.load(open(os.path.join(ROOT, 'data/processed/p084/e2/pcl', PANEL, 'eng_lists.json')))
        I['ENG'] = E84
        for name in ('gl', 'ice'):
            D = I['GL'] if name == 'gl' else I['ICE']
            for m, d in R71._load_add(os.path.join(ROOT, 'data/processed/p084/g0', PANEL), name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    if c not in tg:
                        tg[c] = v
    return I
AG_NB = '/kaggle/working/p086_agree.json'


def main():
    import numpy as np, pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p076_funnel as F
    import p079_replay as P79
    ag_local = os.path.join(ROOT, E2D, PANEL, 'p086_agree.json')
    assert os.path.exists(ag_local), '段 1 ① の合意の表が無い'
    nb = json.load(open(NB))
    cells = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    cells = [c.replace(AG_NB, ag_local) for c in cells]
    i22, i23 = F.one(cells, '# [PROP-033 置換 A+p4'), F.one(cells, '# [PROP-033 追加] arm A+p4')
    i24, ih = F.one(cells, '# [PROP-070 追加] 昇格の条件 rel > 150 の健全性'), F.one(cells, '# [PROP-086 追加] engine 2 の合意')
    assert (i23, i24, ih) == (i22 + 1, i22 + 2, i22 + 3)
    c22, c23, c24, ch = cells[i22], cells[i23], cells[i24], cells[ih]
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(os.path.join(OUT, 'comp'), exist_ok=True)
    I = inputs(P79, workers)
    mids = I['mids']
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(OUT, 'comp', 'sample_submission.csv'), index=False)
    res = {}
    # (a) hidden: run_arm の cell 22 の位置に 22 + 23 + 24 + 合意の健全性 (提出物の文字列) を置く
    ca = list(cells)
    ca[i22] = c22 + '\n' + c23 + '\n' + c24 + '\n' + ch
    t0 = time.time()
    rows, meta = P79.run_arm(PANEL, I, ca, 'nb_hidden', 1.0, False, set(), {}, OUT)
    L = open(os.path.join(OUT, 'exec_nb_hidden.log')).read()
    S = {}
    for a, st, m, x in rows:
        S.setdefault(st, {})[m] = x
    V = pd.read_parquet(os.path.join(ROOT, RPD, PANEL, 'p086_variants.parquet'))
    V = V[V.arm == 'P+']
    R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
    diff = {st: sum(S[st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
    res['hidden'] = dict(secs=round(time.time() - t0, 1), diff_vs_stage0_Pplus=diff, p070_ok='[p070] HEALTH_OK' in L, p086_ok='[p086] HEALTH_OK' in L,
                         p086_health=json.load(open(os.path.join(OUT, 'p086_health.json'))),
                         p070_agree86=json.load(open(os.path.join(OUT, 'p070_health.json'))).get('agree86'))
    print('[p086 s1 smoke] hidden', json.dumps(res['hidden'], ensure_ascii=False, default=str), flush=True)
    # (b) commit: run_arm と同じ名前空間を IS_RERUN False で作り、cell 18 後半 → 22 → 23 → 24 → 合意の健全性
    i15 = F.one(cells, '# --- CLAW FIX')
    c15 = cells[i15][cells[i15].index('def gl_of(m):'):]
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), chem=I['chem'],
              ice_fuse=I['ice_fuse'], gl_fuse=I['gl_fuse'], torch=torch_stub, te=I['te'].copy(), COMP=os.path.join(OUT, 'comp'), MAN={'families': None},
              dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE smoke', CLAW_GL_HEALTH='GL smoke', IS_RERUN=False, _sig='p086-smoke',
              LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
              SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ICE_SCORES=I['ICE'], GL_SCORES=I['GL'], ENG=I['ENG'], PC=copy.deepcopy(I['PC']), BASE=copy.deepcopy(I['BASE']),
              GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    ns['In'] = [c22]
    cwd = os.getcwd(); os.chdir(OUT)
    log = io.StringIO()
    ok_exec, err = True, None
    try:
        with contextlib.redirect_stdout(log):
            for nm, code in (('c15', c15), ('c22', c22), ('c23', c23), ('c24', c24), ('h86', ch)):
                exec(compile(code, f'smoke:{nm}', 'exec'), ns)
    except Exception as e:
        ok_exec, err = False, repr(e)
    finally:
        os.chdir(cwd)
    Lc = log.getvalue()
    open(os.path.join(OUT, 'exec_nb_commit.log'), 'w').write(Lc)
    res['commit'] = dict(ok_exec=ok_exec, err=err, p033_line=[l for l in Lc.splitlines() if l.startswith('[p033]')][:1],
                         p070_ok='[p070] HEALTH_OK' in Lc, p086_ok='[p086] HEALTH_OK' in Lc,
                         p070=json.load(open(os.path.join(OUT, 'p070_health.json'))) if ok_exec else None)
    print('[p086 s1 smoke] commit', json.dumps(res['commit'], ensure_ascii=False, default=str)[:1500], flush=True)
    if BASE == 'p084':   # XF の GL2 の被覆のセル (記録だけ): 合成の P62 で exec して行が出る
        ix = [k for k, c in enumerate(cells) if c.startswith('# [PROP-086 追加] XF の対象')]
        assert len(ix) == 1, ix
        nsx = dict(json=json, IS_RERUN=True, P62=dict(n_mol_gl=3, n_cand=30, n_scored=27))
        logx = io.StringIO(); cwd = os.getcwd(); os.chdir(OUT)
        try:
            with contextlib.redirect_stdout(logx):
                exec(compile(cells[ix[0]], 'smoke:x86', 'exec'), nsx)
        finally:
            os.chdir(cwd)
        res['xf_gl2_cell'] = dict(printed='[p086] XF_GL2_COVERAGE' in logx.getvalue(), rate=nsx['P86X']['rate'])
    res['ok'] = bool(not any(res['hidden']['diff_vs_stage0_Pplus'].values()) and res['hidden']['p070_ok'] and res['hidden']['p086_ok']
                     and ok_exec and res['commit']['p070_ok'] and res['commit']['p086_ok']
                     and (BASE == 'p071' or (res['xf_gl2_cell']['printed'] and res['xf_gl2_cell']['rate'] == 0.9)))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p086 s1 smoke] ok =', res['ok'], flush=True)
    assert res['ok']


def fault():
    """故障注入: 合意の表を空 ({}) にして hidden の分岐で cell 18 後半 → 22 → 24 → 合意の健全性 → 健全性が落ちること"""
    import numpy as np, pandas as pd
    import p070_gate0 as G
    import p076_funnel as F
    import p079_replay as P79
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    os.makedirs(os.path.join(OUT, 'fault', 'comp'), exist_ok=True)
    od = os.path.join(OUT, 'fault')
    empty = os.path.join(od, 'empty_agree.json'); json.dump({}, open(empty, 'w'))
    nb = json.load(open(NB))
    cells = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    cells = [c.replace(AG_NB, empty) for c in cells]
    i15, i22 = F.one(cells, '# --- CLAW FIX'), F.one(cells, '# [PROP-033 置換 A+p4')
    c15 = cells[i15][cells[i15].index('def gl_of(m):'):]
    I = inputs(P79, int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    pd.DataFrame({'molecule_id': I['mids'], 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), chem=I['chem'],
              ice_fuse=I['ice_fuse'], gl_fuse=I['gl_fuse'], torch=torch_stub, te=I['te'].copy(), COMP=os.path.join(od, 'comp'), MAN={'families': None},
              dev='cpu', n_err=0, CLAW_ICE_HEALTH='x', CLAW_GL_HEALTH='x', IS_RERUN=True, _sig='p086-fault',
              LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
              SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ICE_SCORES=I['ICE'], GL_SCORES=I['GL'], ENG=I['ENG'], PC=copy.deepcopy(I['PC']), BASE=copy.deepcopy(I['BASE']),
              GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    cwd = os.getcwd(); os.chdir(od)
    log = io.StringIO(); err = None
    try:
        with contextlib.redirect_stdout(log):
            for nm, code in (('c15', c15), ('c22', cells[i22]), ('c24', cells[i22 + 2]), ('h86', cells[i22 + 3])):
                exec(compile(code, f'fault:{nm}', 'exec'), ns)
    except AssertionError as e:
        err = repr(e)
    finally:
        os.chdir(cwd)
    L = log.getvalue()
    r = dict(fired=err is not None and '[p086] HEALTH_FAIL' in L, err=(err or '')[:300], submission_removed=not os.path.exists(os.path.join(od, 'submission.csv')))
    print('[p086 s1 fault]', json.dumps(r, ensure_ascii=False), flush=True)
    d = json.load(open(os.path.join(EV, 'smoke.json'))); d['fault_empty_agree'] = r
    json.dump(d, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    assert r['fired'] and r['submission_removed']


if __name__ == '__main__':
    fault() if '--fault' in sys.argv else main()
