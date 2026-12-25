"""PROP-076 (info、記述): 攻めの本線 casmi26-p071-src の全段を E180 (1,572)・MB116 (116) の全分子で再生し、段ごとに正解がいるか・何位かを残して
「候補を失った損」と「順位の損」に分ける。

stage replay (CPU, .venv_fwd = 主 rdkit 2025.3.6): PROP-070/071 の部分再生 (p070_gate0.build_base・p071_replay.align_base・足した GL/ICE の点・
  p062 G0-1b の 2 回目の GL の保存物) を全分子に広げ、提出 NB (data/processed/kaggle_push/casmi26-p071-src) のセルの文字列を順に exec:
  cell 15 後半 (code 10) → cell 17 (code 13、昇格 rel > 150) → fraggap (code 16) → cell 19 (code 17、融合) → XF (code 21) →
  rank2 (code 23、key = metric_identity) と健全性 (code 24、submission.csv の受け渡し) → stereo 除去 (code 25)。ENG = 新 BIO の engine 2。
  採点経路は変えず、記録の行だけを足す (cell 17: 分岐 / cell 19: 融合の 80 本・群の中の並べ替えの後の 80 本・並べ替えの分岐)。
  identity control (最初に assert): 本線の系譜の保存物と分子ごとに文字列で一致 —
    v4 / c19 / xf = p071 の対象分子は p071 g0 の new:r150、p070 の対象分子は p070 g0 の r150、残りは p059 v4 / p060 fg / p064 fg+xf:pre
    post = p071 の対象分子は smoke_final (提出 NB の rank2) か p071 g0 の new:r150:post (rest1172)、残りは p070 の r150mi:post (metric key の rank2)
  engine 1 の pool の窓の判定用に、分子ごとの target (中性質量の中央値、cell 9 と同じ) も残す。
stage score (CPU, .venv = 公式 rdkit 2026.3.3、casmi.metric の key): 段ごとの正解の順位、最初に消えた段・順位の損の段への割り当て、
  段 × 種類の表 (層別)、枠の損の上限。PubChem の段 1・段 2 は scripts/p076_pcdiag.py の出力 (CPU の logits、E180 のみ) を使う。
出力: data/processed/p076/replay/<panel>/・experiments/evidence/p076-funnel/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p076_funnel.py --stage replay --panel mb116
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p076_funnel.py --stage score
"""
import argparse, contextlib, copy, functools, gc, io, json, os, shutil, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb')
OUT = os.path.join(ROOT, 'data/processed/p076/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p076-funnel')
PANELS = ('mb116', 'e180_400', 'e180_rest1172')
STAGES = ('base60', 'base25', 'eng', 'pc_raw', 'pc_c15', 'v4', 'f80', 'reord80', 'c19', 'xf', 'r2', 'post')


def code_cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def hook(src, anchor, add, after=True):
    """セルの文字列に記録の行を 1 か所だけ足す (anchor の出現数 1 を assert)。採点経路の行は変えない"""
    assert src.count(anchor) == 1, (anchor, src.count(anchor))
    return src.replace(anchor, anchor + add if after else add + anchor)


# ------------------------------------------------------------------------------------------------ replay
def reference(panel, mids):
    """本線の系譜の保存物から、段ごとの参照の文字列 (分子 → SMILES 列) を組む"""
    import pandas as pd
    import p070_gate0 as G
    import p071_replay as R

    def dct(path, name):
        V = pd.read_parquet(path)
        V = V[V.variant == name]
        return dict(zip(V.molecule_id.astype(str), V.smiles.astype(str)))
    v71 = os.path.join(R.pdir(panel), 'p071_variants.parquet')
    v70 = os.path.join(ROOT, 'data/processed/p070/g0', panel, 'p070_variants.parquet')
    t71 = set(json.load(open(os.path.join(R.pdir(panel), 'p071_meta.json')))['targets'])
    t70 = set(json.load(open(os.path.join(ROOT, 'data/processed/p070/g0', panel, 'p070_meta.json')))['targets'])
    base = {'v4': G.p059_v4(panel),
            'c19': dct(os.path.join(ROOT, 'data/processed/p060/local', panel, 'p060_variants.parquet'), 'fg'),
            'xf': dct(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet'), 'fg+xf:pre')}
    ref, src = {}, {}
    for st in ('v4', 'c19', 'xf'):
        a71, a70 = dct(v71, f'new:r150:{st}'), dct(v70, f'r150:{st}')
        ref[st] = {m: (a71[m] if m in t71 else a70[m] if m in t70 else base[st][m]) for m in mids}
    if panel in ('e180_400', 'mb116'):
        S = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p071-nb/smoke_final.parquet'))
        S = S[S.panel == panel]
        p71 = dict(zip(S.molecule_id.astype(str), S.smiles.astype(str)))
        src71 = 'p071 smoke_final (提出 NB の rank2 = metric key)'
    else:
        p71 = dct(v71, 'new:r150:post')
        src71 = 'p071 g0_v2 new:r150:post (rank2 の key = score_key)'
    mi70 = dct(os.path.join(ROOT, 'data/processed/p070/g0', panel, 'p070_mi_variants.parquet'), 'r150mi:post')
    ref['post'] = {m: (p71[m] if m in t71 else mi70[m]) for m in mids}
    src = dict(n_t71=len(t71 & set(mids)), n_t70_only=len((t70 - t71) & set(mids)), post_t71=src71,
               post_rest='p070 r150mi:post (rank2 の key = metric key、omer v3)')
    return ref, src, sorted(t71), sorted(t70)


def replay_panel(panel, cells, workers):
    import numpy as np, pandas as pd
    import p070_gate0 as G
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    chem, ice_fuse, gl_fuse = R._mods()
    t0 = time.time()
    work = G.PANELS[panel]
    od = os.path.join(OUT, panel)
    assert not os.path.exists(os.path.join(od, 'p076_variants.parquet')), f'{od} に出力が既にある'
    os.makedirs(od, exist_ok=True)
    te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te_all['molecule_id'] = te_all.molecule_id.astype(str)
    mids = list(dict.fromkeys(te_all.molecule_id))
    te = te_all.copy()
    comp = os.path.join(od, 'comp')
    os.makedirs(comp, exist_ok=True)
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
    # target (cell 9 と同じ: 中性質量の中央値)
    te_all['nm'] = chem.neutral_mass(te_all.precursor_mz.values.astype(np.float64), te_all.adduct.values)
    target = {m: float(np.median(g.nm.values[np.isfinite(g.nm.values)])) if np.isfinite(g.nm.values).any() else None
              for m, g in te_all.groupby('molecule_id')}
    wk = os.path.join(ROOT, work, G.WK)
    ENG = R.eng('new', panel)
    assert set(mids) <= set(ENG), f'{panel}: 新 BIO の engine 2 の list に無い分子 {len(set(mids) - set(ENG))}'
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
    n_align = R.align_base(BASE, PC_RAW, panel, mids, chem)
    od71 = R.pdir(panel)
    n_add = {}
    for name, D in (('gl', GL), ('ice', ICE)):          # p071 で足した点 (新 BIO で初めて候補になる文字列)
        k = 0
        for m, d in R._load_add(od71, name).items():
            tg = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tg:
                    tg[c] = v; k += 1
        n_add[name] = k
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
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    rows = []
    base60 = {m: list(BASE[m][0]) for m in mids}
    rows += [('base60', m, ';'.join(base60[m])) for m in mids]
    rows += [('eng', m, ';'.join((ENG.get(m) or {}).get('smiles') or [])) for m in mids]
    rows += [('pc_raw', m, ';'.join((PC_RAW.get(m) or {}).get('pc') or [])) for m in mids]
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
              ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=torch_stub, te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0,
              CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay', IS_RERUN=True, _sig='p076-replay',
              LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
              SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE, GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0),
              _P76={}, _F76={}, _R76={}, _B76={})
    i15 = one(cells, '# --- CLAW FIX')
    i17 = one(cells, '# [PROP-033 置換 A+p4')
    ifg = one(cells, '# [PROP-060 追加: fraggap')
    i19 = one(cells, '# [PROP-042 置換: cell 19')
    ixf = one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert cells[i17].count('(rel > 150.0)') == 1 and cells[ir2].count('metric_identity(s)') == 1
    c15 = cells[i15][cells[i15].index('def gl_of(m):'):]
    c17 = hook(cells[i17], "    rows.append((mid, ';'.join(final[:25])))\n",
               "    _P76[str(mid)] = dict(stats)   # [p076 記録] この分子までの分岐の累計 (差分で分岐を読む)\n")
    c19 = hook(cells[i19], "            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])\n",
               "            _F76[str(mid)] = list(fsm)   # [p076 記録] 融合の 80 本 (並べ替えの前)\n")
    c19 = hook(c19, "            changed += int(bool(vs) and fsm[:1] != vs[:1])\n",
               "            _R76[str(mid)] = list(fsm)   # [p076 記録] 群の中の並べ替えの後の 80 本\n"
               "            _B76[str(mid)] = ('fg' if (FRAG_GAP.get(str(mid)) and not gl_of(mid) and not any(v is not None for v in ice.values())) "
               "else 'gl' if (ice and gl_of(mid)) else 'ice' if ice else 'none')   # [p076 記録] 並べ替えの分岐\n", after=False)
    fgc = cells[ifg]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    xfc = cells[ixf]
    seq = [('v4', c17), ('fg', fgc), ('c19', c19), ('xf', xfc), ('r2', cells[ir2]), ('r2h', cells[ir2h]), ('post', cells[ipost])]
    cwd = os.getcwd(); os.chdir(od)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            exec(compile(c15, f'{panel}:c15', 'exec'), ns)
            rows += [('base25', m, ';'.join(ns['BASE'][m][0])) for m in mids]
            rows += [('pc_c15', m, ';'.join((ns['PC'].get(m) or {}).get('pc') or [])) for m in mids]
            for st, code in seq:
                exec(compile(code, f'{panel}:{st}', 'exec'), ns)
                if st in ('v4', 'c19', 'xf', 'post'):
                    s = pd.read_csv('submission.csv')
                    rows += [(st, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                elif st == 'r2':
                    s = pd.read_csv('submission_p68.csv')
                    rows += [('r2', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
    finally:
        os.chdir(cwd)
    L = log.getvalue()
    open(os.path.join(od, 'exec.log'), 'w').write(L)
    assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L, f'{panel}: except'
    assert '[p068] HEALTH_OK' in L, f'{panel}: rank2 の健全性が通らない'
    rows += [('f80', m, ';'.join(ns['_F76'][m])) for m in mids if m in ns['_F76']]
    rows += [('reord80', m, ';'.join(ns['_R76'][m])) for m in mids if m in ns['_R76']]
    # cell 17 の分岐 (累計の差分)
    prev, branch = dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0), {}
    for m in mids:
        cur = ns['_P76'][m]
        d = {k: cur[k] - prev[k] for k in prev}
        assert sum(d[k] for k in ('untouched', 'gentle', 'aggressive', 'no_pc')) == 1, (m, d)
        branch[m] = dict(gate=[k for k in ('untouched', 'gentle', 'aggressive', 'no_pc') if d[k]][0], promoted=bool(d['promoted']))
        prev = cur
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
    ref, refsrc, t71, t70 = reference(panel, mids)
    ic = {}
    for st in ('v4', 'c19', 'xf', 'post'):
        bad = [m for m in mids if S[st][m] != ref[st][m]]
        ic[st] = dict(n=len(mids), n_mismatch=len(bad), examples=bad[:5])
    meta = dict(panel=panel, n_mol=len(mids), smiles_source=src_n, unresolved=unresolved, n_base_aligned=n_align, n_added_scores=n_add,
                identity_control=ic, reference=refsrc, merge=dict(ns['stats']), xf=dict(ns['P62']), r2=dict(ns['P68']),
                n_c19_fail=int(ns['N_C19_FAIL']), n_fg_reordered=int(ns['N_FG_REORDERED']),
                gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)), secs=round(time.time() - t0, 1))
    per = pd.DataFrame([dict(molecule_id=m, target=target[m], lib_max=float(BASE[m][2]) if len(BASE[m]) > 2 else None,
                             gate=branch[m]['gate'], promoted=branch[m]['promoted'], fuse_branch=ns['_B76'].get(m, 'no_eng'),
                             xf_moved=m in ns['P62_LISTS'], r2_changed=m in ns['P68_LISTS'], gl2_missing=m in meta['gl2_missing_mol'],
                             t71=m in t71, t70=m in t70,
                             rel=(None if not (PC_RAW.get(m) or {}).get('pc') else
                                  ((PC_RAW[m]['fz_top'] if PC_RAW[m].get('fz_top') is not None else PC_RAW[m]['pc_fz'][0]) - PC_RAW[m]['best_pool_fz']
                                   if np.isfinite(PC_RAW[m]['best_pool_fz']) else 1e9)))
                        for m in mids])
    V.to_parquet(os.path.join(od, 'p076_variants.parquet'), index=False)
    per.to_parquet(os.path.join(od, 'p076_per.parquet'), index=False)
    json.dump(meta, open(os.path.join(od, 'p076_meta.json'), 'w'), indent=1, default=str)
    print(f'[p076 replay] {panel} done {meta["secs"]}s identity', json.dumps(ic), 'merge', meta['merge'], flush=True)
    assert not any(v['n_mismatch'] for v in ic.values()), ic


def stage_replay(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for p in panels:
        replay_panel(p, cells, workers)


def nb_post_ref(panel, xf_ref, cells, workdir):
    """post の参照を提出 NB のセルそのもので作る: 参照の XF 後の list (p064 / p070 / p071 の保存物、本再生の出力ではない) に
    rank2 (code 23、key = metric_identity) → 健全性 (code 24、submission.csv の受け渡し) → stereo 除去 (code 25) を当てる"""
    import numpy as np, pandas as pd
    import p071_replay as R
    from rdkit import Chem
    chem, _, _ = R._mods()
    i19 = one(cells, '# [PROP-042 置換: cell 19')
    c19 = cells[i19]
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    mids = list(xf_ref)
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, chem=chem, _Ch2=Chem, te=te, ENG=R.eng('new', panel),
              _sig='p076-idcheck')
    exec(compile(c19[c19.index('from functools import lru_cache'):c19.index('def fuse2(')], 'c19_identity', 'exec'), ns)
    os.makedirs(workdir, exist_ok=True)
    cwd = os.getcwd(); os.chdir(workdir)
    try:
        pd.DataFrame({'molecule_id': mids, 'smiles': [xf_ref[m] for m in mids]}).to_csv('submission.csv', index=False)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for i in (ir2, ir2h, ipost):
                exec(compile(cells[i], f'idcheck:{i}', 'exec'), ns)
        assert '[p068] HEALTH_OK' in log.getvalue()
        out = pd.read_csv('submission.csv')
    finally:
        os.chdir(cwd)
    return dict(zip(out.molecule_id.astype(str), out.smiles.astype(str)))


def stage_idcheck(panels):
    """identity control の読み直し (.venv_fwd = 主 rdkit 2025.3.6、文字列の完全一致、緩めない)。
    replay の段階の post の参照のうち p071 の対象外の分子は p070 の r150mi:post で、これは提出 NB の rank2 セルではなく同じ規則の
    別実装 (omer v3 の e2r2_row) だった。x1 が既に 2 位にいると、omer は list の文字列を残し ('already_rank2' で動かさない)、
    NB は [r1, x1, 残り] を組み直して x1 の文字列を 2 位に置き後ろの同じ key を落とす → 同じ key の別表記 (MB116 の 1 分子) で
    文字列がずれる。参照を「参照の XF 後の list に提出 NB の rank2 と stereo 除去のセルを当てたもの」に替え、全段で文字列の一致を assert"""
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = code_cells()
    for panel in panels:
        od = os.path.join(OUT, panel)
        meta = json.load(open(os.path.join(od, 'p076_meta.json')))
        V = pd.read_parquet(os.path.join(od, 'p076_variants.parquet'))
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        mids = list(S['post'])
        ref, refsrc, t71, _ = reference(panel, mids)
        omer = dict(ref['post'])
        nbp = nb_post_ref(panel, ref['xf'], cells, os.path.join(od, 'idcheck'))
        t71s = set(t71)
        ref['post'] = {m: (omer[m] if m in t71s else nbp[m]) for m in mids}     # p071 の対象は smoke_final (提出 NB の rank2) のまま
        ic = {}
        for st in ('v4', 'c19', 'xf', 'post'):
            bad = [m for m in mids if S[st][m] != ref[st][m]]
            ic[st] = dict(n=len(mids), n_mismatch=len(bad), examples=bad[:5])
        cmp = dict(nb_vs_omer_post_diff=[m for m in mids if m not in t71s and nbp[m] != omer[m]],
                   nb_vs_t71_ref_post_diff=[m for m in mids if m in t71s and nbp[m] != omer[m]])
        meta.setdefault('identity_control_replay_assert', meta['identity_control'])
        meta['identity_control'] = ic
        meta['identity_reference_post'] = dict(t71=refsrc['post_t71'], rest='参照の XF 後の list に提出 NB の rank2 (code 23・24) と stereo 除去 (code 25) を当てた文字列')
        meta['identity_reference_compare'] = cmp
        meta.pop('identity_string_only', None)
        json.dump(meta, open(os.path.join(od, 'p076_meta.json'), 'w'), indent=1, default=str)
        print('[p076 idcheck]', panel, json.dumps(ic), json.dumps(cmp), flush=True)
        assert not any(v['n_mismatch'] for v in ic.values()), ic


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['replay', 'idcheck', 'score'], required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    panels = a.panel or list(PANELS)
    if a.stage == 'replay':
        stage_replay(panels)
    elif a.stage == 'idcheck':
        stage_idcheck(panels)
    else:
        from p076_score import stage_score
        stage_score(panels)
