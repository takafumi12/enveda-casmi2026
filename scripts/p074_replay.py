"""PROP-074 gate 0 (全段の部分再生、記述): 本線 p071 の engine 2 の ranker を seed bag + depth 7 (dmitrii v51 の 4 行) にしたとき、
提出 NB (casmi26-p071-src) のセルの文字列で cell 15 後半 → GL 健全性 → cell 17 → p070 健全性 → fraggap → cell 19 → XF → rank2
(key = metric_identity) → rank2 健全性 → stereo 除去 を通した最終 list で、正解の順位・1 位・MRR の変化を数える。
回し方は scripts/p071_smoke.py の parity と同じ (同じ BASE・PC・ICE/GL の保存物 + PROP-071 で足した点、XF の 2 回目の GL は p062 G0-1b)。

arm (ENG だけ替える):
  base    = data/processed/p071/e2/new/<panel>   (本線 = p071、ours 4 GBM・pv 8 GBM・depth 6)
  bag     = data/processed/p074/e2/bag/<panel>   (v51: ours 12 GBM・pv 8 GBM・depth 7)
  bagalt  = bag の seed 集合違い (床)
  basealt = base の seed 集合違い (床)
  stage cands (CPU, .venv_fwd): 対象 = engine 2 の list (上位 40 の文字列) が base とどれかの arm で違う分子 + 対照 12/panel。
               cell 15 の ICE_UNION を arm ごとに再現し、base の候補に無い文字列で点の無いもの (GL: [M+H]+ のある分子、ICE: GL の無い分子) を数える
  stage gpu  (GPU, .venv_fwd): 足りない候補だけ GL と ICE を p042 と同じ runner・site で点付け (p071_replay.stage_gpu と同じ)
  stage replay (CPU, .venv_fwd): arm ごとに提出 NB のセルを exec。identity control: base の cell 17 出力 = p071 new:r150:v4 → p070 r150:v4 →
               p059 v4、XF 後 = p071 new:r150:xf → p070 r150:xf → p064 fg+xf:pre、最終 = p071 smoke の p71:post (ある分子だけ)。不一致 0 を assert
  stage score (CPU, .venv = 公式 rdkit 2026.3.3): casmi.metric の key で正解の順位、panel 全体の paired Δ (触らない分子は 0)、engine 2 の list 単独の MRR
出力: data/processed/p074/g0/<panel>/・experiments/evidence/p074-gate0/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p074_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p074_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p074_replay.py --stage replay --panel mb116
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p074_replay.py --stage score
"""
import argparse, contextlib, copy, gc, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p070_gate0 as G  # noqa: E402
import p071_replay as R  # noqa: E402

# 試験は P074_OUT=<scratch> P074_LIMIT=<n> (対象を先頭 n 分子に絞る) で本番の出力を汚さない
OUT = os.environ.get('P074_OUT') or os.path.join(ROOT, 'data/processed/p074/g0')
EV = os.path.join(OUT, 'evidence') if os.environ.get('P074_OUT') else os.path.join(ROOT, 'experiments/evidence/p074-gate0')
LIMIT = int(os.environ.get('P074_LIMIT', '0'))
NB = os.environ.get('P074_NB') or os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb')
# smoke (scripts/p074_smoke.py) は P074_NB=<提出 NB> P074_ARMS=base,d7 で提出 NB のセルを回す (d7 = 提出版の engine 2、seed の行なし)
ARMS = os.environ.get('P074_ARMS', 'base,bag,bagalt,basealt').split(',')
PANELS = ['mb116', 'e180_400', 'e180_rest1172']
N_CTRL = 12


def eng(arm, panel):
    if arm != 'base' and arm != 'bag' and os.environ.get('P074_PVSEED'):      # 試験・診断: 1 回目の床 (pv の seed だけ違う) を使う
        arm = arm + '_pvseed'
    d = os.path.join(ROOT, 'data/processed/p071/e2/new' if arm == 'base' else f'data/processed/p074/e2/{arm}', panel, 'eng_lists.json')
    return json.load(open(d))


def pdir(panel):
    return os.path.join(OUT, panel)


def saved_scores(panel, mids, workers, chem):
    """BASE・PC・ICE/GL の保存物 (+ PROP-071 で足した点)。p071_smoke の parity と同じ作り方。"""
    BASE, ICE, GL, src_n, unresolved = G.build_base(panel, G.PANELS[panel], mids, workers, chem)
    wk = os.path.join(ROOT, G.PANELS[panel], G.WK)
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    n_align = R.align_base(BASE, PC_RAW, panel, mids, chem)
    od71 = R.pdir(panel)
    for name, D in (('gl', GL), ('ice', ICE)):
        for m, d in R._load_add(od71, name).items():
            tg = D.setdefault(m, {})
            for c, v in d.items():
                tg.setdefault(c, v)
    return BASE, ICE, GL, PC_RAW, dict(smiles_source=src_n, unresolved=unresolved, n_base_aligned=n_align)


def targets(panel):
    import numpy as np
    E = {a: eng(a, panel) for a in ARMS}
    mids = sorted(E['base'])
    assert all(sorted(E[a]) == mids for a in ARMS), panel
    ch = [m for m in mids if any(E[a][m]['smiles'][:40] != E['base'][m]['smiles'][:40] for a in ARMS[1:])]
    rest = [m for m in mids if m not in set(ch)]
    ctrl = sorted(np.random.default_rng(74).choice(rest, size=min(N_CTRL, len(rest)), replace=False).tolist()) if rest else []
    if LIMIT:
        ch, ctrl = ch[:LIMIT], ctrl[:2]
    return ch, ctrl, E


def stage_cands(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    chem, ice_fuse, _ = R._mods()
    form = R._form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        tgt, ctrl, E = targets(panel)
        mids = tgt + ctrl
        BASE, ICE, GL, PC, bmeta = saved_scores(panel, mids, workers, chem)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
        C = {a: R.ice_union(BASE, PC, E[a], mids, ice_fuse, form) for a in ARMS}
        miss_gl, miss_ice = {}, {}
        per_arm = {}
        for a in ARMS[1:]:
            per_arm[a] = dict(new_cand=0, mols_new_cand=0)
        for m in mids:
            old = set(C['base'].get(m, []))
            si, sg = set(ICE.get(m) or {}), set(GL.get(m) or {})
            gl_any = any(v is not None for v in (GL.get(m) or {}).values())
            new_all = []
            for a in ARMS[1:]:
                new = [c for c in C[a].get(m, []) if c not in old]
                per_arm[a]['new_cand'] += len(new); per_arm[a]['mols_new_cand'] += int(bool(new))
                new_all += new
            new_all = list(dict.fromkeys(new_all))
            g = [c for c in new_all if c not in sg]
            if g and m in has_h:
                miss_gl[m] = g
            i = [c for c in new_all if c not in si]
            if i and not gl_any:
                miss_ice[m] = i
        od = pdir(panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_mol=len(E['base']), n_target=len(tgt), n_ctrl=len(ctrl), targets=tgt, controls=ctrl, **bmeta,
                    base_cand=sum(len(v) for v in C['base'].values()), per_arm=per_arm,
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p074 cands]', panel, json.dumps({k: v for k, v in meta.items() if k not in ('targets', 'controls', 'unresolved')}), flush=True)


def stage_gpu(panels):
    # p071_replay.stage_gpu を p074 の dir で (pdir だけ差し替える)
    orig = R.pdir
    R.pdir = pdir
    try:
        for p in panels:
            M = json.load(open(os.path.join(pdir(p), 'missing.json')))
            if not M['gl'] and not M['ice']:
                json.dump({}, open(os.path.join(pdir(p), 'gpu_meta.json'), 'w'))
                print('[p074 gpu]', p, 'nothing to score', flush=True)
                continue
            R.stage_gpu([p])
    finally:
        R.pdir = orig


def code_cells(path):
    nb = json.load(open(path))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def exe(ns, code, tag):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, tag, 'exec'), ns)
    return buf.getvalue()


def refs(panel, mids):
    """identity control の基準 (base の段ごと)。{stage: {mid: smiles}} (基準の無い分子は入れない)"""
    import pandas as pd

    def dct(path, name):
        V = pd.read_parquet(path)
        V = V[V.variant == name]
        return dict(zip(V.molecule_id.astype(str), V.smiles.astype(str)))
    V71 = os.path.join(R.pdir(panel), 'p071_variants.parquet')
    V70 = os.path.join(ROOT, 'data/processed/p070/g0', panel, 'p070_variants.parquet')
    V64 = os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet')
    v4 = dict(G.p059_v4(panel)); v4.update(dct(V70, 'r150:v4')); v4.update(dct(V71, 'new:r150:v4'))
    xf = dct(V64, 'fg+xf:pre'); xf.update(dct(V70, 'r150:xf')); xf.update(dct(V71, 'new:r150:xf'))
    S = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p071-nb/smoke_final.parquet'))
    S = S[S.panel == panel]
    post = dict(zip(S.molecule_id.astype(str), S.smiles.astype(str)))
    return {st: {m: d[m] for m in mids if m in d} for st, d in (('v4', v4), ('xf', xf), ('post', post))}


def replay_panel(panel, cells, workers):
    import numpy as np, pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import p071_parts as Q
    from p070_rel import TAG as TAG70, C11_HEAD
    chem, ice_fuse, gl_fuse = R._mods()
    t0 = time.time()
    od = pdir(panel)
    assert not os.path.exists(os.path.join(od, 'p074_variants.parquet')), f'{od} に出力が既にある'
    cm = json.load(open(os.path.join(od, 'cands_meta.json')))
    M = json.load(open(os.path.join(od, 'missing.json')))
    tgt, ctrl = cm['targets'], cm['controls']
    mids = tgt + ctrl
    ENGS = {a: eng(a, panel) for a in ARMS}
    ibio, igl = [k for k, c in enumerate(cells) if c.startswith(Q.TAG)]
    i15, i17, ih70 = one(cells, '# --- CLAW FIX'), one(cells, C11_HEAD), one(cells, TAG70)
    ifg, i19, ixf = one(cells, '# [PROP-060 追加: fraggap'), one(cells, '# [PROP-042 置換: cell 19'), one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert igl == i15 + 1 and cells[ir2].count('metric_identity(s)') == 1
    te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
    assert te.molecule_id.astype(str).nunique() == len(mids)
    wdp = os.path.join(od, 'work'); comp = os.path.join(wdp, 'comp'); os.makedirs(comp, exist_ok=True)
    pd.DataFrame({'molecule_id': list(te.molecule_id.astype(str).unique()), 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
    BASE, ICE, GL, PC_RAW, bmeta = saved_scores(panel, mids, workers, chem)
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    add = dict(gl=R._load_add(od, 'gl'), ice=R._load_add(od, 'ice'))
    n_add = {}
    for name, D in (('gl', GL), ('ice', ICE)):
        k = 0
        for m, d in add[name].items():
            tg = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tg:
                    tg[c] = v; k += 1
        n_add[name] = k
    miss_after = dict(gl=sum(c not in (GL.get(m) or {}) for m, cs in M['gl'].items() for c in cs),
                      ice=sum(c not in (ICE.get(m) or {}) for m, cs in M['ice'].items() for c in cs))
    for m in mids:
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < G.LIB_TAU:
            p['pc_form'] = [CalcMolFormula(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else x for x in p['pc']]
    GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json')))
    gl2_log = []

    def fake_run_gl(pkg_dir, items, workdir='', **kw):      # 2 回目の GL = G0-1b の保存物。無い候補は None (XF は動かさない側)
        out = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            gl2_log.append(dict(molecule_id=m, n_missing=sum(c not in sv for c in cs)))
            out[m] = {c: sv.get(c) for c in cs}
        return out
    gl_mod = types.SimpleNamespace(**{k: getattr(gl_fuse, k) for k in dir(gl_fuse) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    fg = cells[ifg]
    assert fg.count("'/kaggle/working") == 3
    fg = fg.replace("'/kaggle/working", "'" + wdp)
    rows = []
    meta = dict(panel=panel, n_target=len(tgt), n_ctrl=len(ctrl), n_added_scores=n_add, missing_after_add=miss_after, **bmeta)
    cwd = os.getcwd(); os.chdir(wdp)
    try:
        for arm in ARMS:
            ta = time.time()
            gl_items = [dict(mid=m, cands=list(GL[m])) for m in mids if GL.get(m)]
            ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
                      ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)),
                      te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
                      IS_RERUN=True, _sig='p074-gate0', LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0,
                      ICE_PC=True, BASE_ICE=False, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
                      ICE_SCORES=copy.deepcopy(ICE), GL_SCORES=copy.deepcopy(GL), ENG=copy.deepcopy(ENGS[arm]), PC=copy.deepcopy(PC),
                      BASE=copy.deepcopy(BASE), GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
                      ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
                      gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0),
                      gl_items=gl_items, P71={'mode': 'hidden'}, _bad71=[])
            gl2_log.clear()
            logs = {}
            logs['c15'] = exe(ns, cells[i15][cells[i15].index('def gl_of(m):'):], f'{arm}:c15tail')
            logs['gl_h'] = exe(ns, cells[igl], f'{arm}:gl_health')
            for st, i in (('v4', i17), ('h70', ih70), ('fg', None), ('c19', i19), ('xf', ixf), ('r2', ir2), ('r2h', ir2h), ('post', ipost)):
                logs[st] = exe(ns, fg if st == 'fg' else cells[i], f'{arm}:{st}')
                if st in ('v4', 'c19', 'xf', 'post'):
                    s = pd.read_csv('submission.csv')
                    rows += [(f'{arm}:{st}', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            L = ''.join(logs.values())
            assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L, f'{panel} {arm}: except'
            ok = {k: f'{t} HEALTH_OK' in logs[st] for k, t, st in (('p071_gl', '[p071]', 'gl_h'), ('p070', '[p070]', 'h70'), ('p068', '[p068]', 'r2h'))}
            meta[arm] = dict(health_ok=ok, merge=dict(ns['stats']), n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']),
                             r2={k: v for k, v in ns['P68'].items() if isinstance(v, (int, float, str))},
                             gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                             gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)), secs=round(time.time() - ta, 1))
            assert all(ok.values()), (panel, arm, ok)
            print(f'[p074 g0] {panel} {arm}', json.dumps(dict(xf=meta[arm]['xf'].get('n_moved'), r2=meta[arm]['r2'].get('guess'),
                                                              gl2_missing_mol=len(meta[arm]['gl2_missing_mol']), secs=meta[arm]['secs'])), flush=True)
    finally:
        os.chdir(cwd)
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
    ic = {}
    for st, r in refs(panel, mids).items():
        bad = [m for m in r if S[f'base:{st}'][m] != r[m]]
        ic[st] = dict(n=len(r), n_mismatch=len(bad), examples=bad[:5])
    meta['identity_control'] = ic
    meta['ctrl_arm_diff'] = {a: sum(S[f'{a}:post'][m] != S['base:post'][m] for m in ctrl) for a in ARMS[1:]}
    meta['targets'] = tgt; meta['controls'] = ctrl
    meta['secs'] = round(time.time() - t0, 1)
    V.to_parquet(os.path.join(od, 'p074_variants.parquet'), index=False)
    json.dump(meta, open(os.path.join(od, 'p074_meta.json'), 'w'), indent=1, default=str)
    print(f'[p074 g0] {panel} done {meta["secs"]}s identity', json.dumps(ic), 'ctrl', meta['ctrl_arm_diff'], flush=True)
    assert not any(v['n_mismatch'] for v in ic.values()), ic
    assert not any(meta['ctrl_arm_diff'].values()), meta['ctrl_arm_diff']


def stage_replay(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = code_cells(NB)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for p in panels:
        replay_panel(p, cells, workers)


def stage_score(panels):
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok
    from p047_analyze import is_peptide
    from concurrent.futures import ProcessPoolExecutor
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))       # PROP-070・071 と同じ「E180 兄弟なし」の層
    rows = []
    n_panel = {}
    for panel in panels:
        od = pdir(panel)
        meta = json.load(open(os.path.join(od, 'p074_meta.json')))
        assert not any(v['n_mismatch'] for v in meta['identity_control'].values()), meta['identity_control']
        cm = json.load(open(os.path.join(od, 'cands_meta.json')))
        n_panel[panel] = cm['n_mol']
        V = pd.read_parquet(os.path.join(od, 'p074_variants.parquet'))
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        E = {a: eng(a, panel) for a in ARMS}
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
        truth = dict(zip(truth.molecule_id.astype(str), truth.key))
        tgt = meta['targets']
        allm = sorted(E['base'])
        uniq = sorted({x for v in S for m in tgt for x in S[v][m].split(';') if x and x != 'CCO'}
                      | {x for a in ARMS for m in allm for x in E[a][m]['smiles'][:25]})
        with ProcessPoolExecutor(workers) as ex:
            K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=32)))

        def keys_of(toks):
            toks = dedupe_candidates([x for x in toks if x and x != 'CCO'], 25)
            return [K.get(g) or metric_key(g) for g in toks]

        def rank_of(toks, tk):
            L = keys_of(toks)
            return L.index(tk) + 1 if tk in L else 26
        tg = set(tgt)
        for m in allm:
            d = dict(panel=panel, molecule_id=m, target=m in tg)
            for a in ARMS:
                d[f'{a}:eng'] = rank_of(E[a][m]['smiles'][:25], truth[m])      # engine 2 の list 単独
                d[f'{a}:eng_top1'] = E[a][m]['smiles'][0] if E[a][m]['smiles'] else ''
                for st in ('c19', 'xf', 'post'):
                    d[f'{a}:{st}'] = rank_of(S[f'{a}:{st}'][m].split(';'), truth[m]) if m in tg else None
            if m in tg:
                kb = keys_of(S['base:post'][m].split(';'))
                for a in ARMS[1:]:
                    d[f'{a}:final_changed'] = keys_of(S[f'{a}:post'][m].split(';')) != kb
                    d[f'{a}:top1_changed'] = keys_of(S[f'{a}:post'][m].split(';'))[:1] != kb[:1]
            d['sib'] = bool(is_sib.get(m, False)) if panel != 'mb116' else None
            rows.append(d)
    R_ = pd.DataFrame(rows)
    # 対象外の分子は engine 2 の list が全 arm で同じ → 最終も同じ (段は分子ごとに独立)。対象外の rank は base の最終を使えないので 0 差として扱う
    pep = {}
    if 'mb116' in panels:
        from rdkit import Chem
        tmm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/mb116/truth.parquet'))
        pep = {str(m): bool(is_peptide(Chem.MolFromSmiles(s))) for m, s in zip(tmm.molecule_id, tmm.smiles)}
    rr = lambda r: (1.0 / r) if r <= 25 else 0.0

    def block(sub, n, a, b, st='post'):
        s2 = sub[sub.target] if st != 'eng' else sub
        x = s2[f'{a}:{st}'].map(rr).values; y = s2[f'{b}:{st}'].map(rr).values
        d = y - x
        full_a = np.concatenate([x, np.zeros(n - len(x))]); full_b = np.concatenate([y, np.zeros(n - len(y))])
        lo_hi = paired_delta_ci(full_a, full_b)[1] if len(full_a) > 1 else (np.nan, np.nan)
        out = dict(n_panel=n, n_touched=len(s2), delta=round(float(d.sum() / n), 4),
                   up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()),
                   top1_gain=int(((s2[f'{a}:{st}'] != 1) & (s2[f'{b}:{st}'] == 1)).sum()),
                   top1_loss=int(((s2[f'{a}:{st}'] == 1) & (s2[f'{b}:{st}'] != 1)).sum()),
                   ci=[round(float(v), 5) for v in lo_hi], sd_full=round(float((full_b - full_a).std(ddof=1)), 4))
        if st == 'post' and a == 'base':
            out['n_final_changed'] = int(s2[f'{b}:final_changed'].sum()); out['n_top1_changed'] = int(s2[f'{b}:top1_changed'].sum())
        if len(s2) == n:      # 全分子がそろう段 (engine 2 の list 単独) だけ MRR の絶対値を書く
            out['mrr_a'] = round(float(full_a.mean()), 4); out['mrr_b'] = round(float(full_b.mean()), 4)
        if st == 'eng':
            out['n_eng_top1_changed'] = int((s2[f'{a}:eng_top1'] != s2[f'{b}:eng_top1']).sum())
        return out
    groups = {p: (R_[R_.panel == p], n_panel[p]) for p in panels}
    if all(p in panels for p in ('e180_400', 'e180_rest1172')):
        groups['E180_1572'] = (R_[R_.panel.str.startswith('e180')], n_panel['e180_400'] + n_panel['e180_rest1172'])
        sub = R_[R_.panel.str.startswith('e180') & (R_.sib == False)]  # noqa: E712
        groups['E180_nosib'] = (sub, len(sub))
    if pep:
        sub = R_[(R_.panel == 'mb116') & ~R_.molecule_id.map(pep).fillna(False).astype(bool)]
        groups['MB116_nonpeptide'] = (sub, len(sub))
    if 'mb116' in panels and 'E180_1572' in groups:
        groups['ALL_1688'] = (R_, sum(n_panel.values()))
    summ = {}
    comps = {'bag_vs_base': ('base', 'bag'), 'bagalt_vs_base': ('base', 'bagalt'), 'basealt_vs_base': ('base', 'basealt'),
             'floor_bag': ('bag', 'bagalt'), 'bag_vs_basealt': ('basealt', 'bag')}
    for g, (sub, n) in groups.items():
        summ[g] = {}
        for c, (a, b) in comps.items():
            summ[g][c] = {st: block(sub, n, a, b, st) for st in ('eng', 'c19', 'xf', 'post')}
        print('[p074 score]', g, json.dumps({c: summ[g][c]['post'] for c in comps}), flush=True)
    os.makedirs(EV, exist_ok=True)
    R_.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    json.dump(summ, open(os.path.join(EV, 'g0.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['cands', 'gpu', 'replay', 'score'], required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    panels = a.panel or PANELS
    dict(cands=stage_cands, gpu=stage_gpu, replay=stage_replay, score=stage_score)[a.stage](panels)
