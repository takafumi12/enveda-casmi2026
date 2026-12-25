"""PROP-084 ④ U7 (手元の再生、記述 + 拒否・区分の判定): engine 2 に PubChemLite を足したとき (arm new = +PCL) と足さないとき
(arm old = 本線 p071 の engine 2 = 新 BIO) で、本線 p071 の cell 15 後半 → cell 17 (rel150) → fraggap → cell 19 (fuse2) → XF → rank2 →
stereo 除去 を通した最終 list の正解の順位・最終 25 本の変化を数える。scripts/p071_replay.py の写しで、変えたのは:
  - ENG: old = data/processed/p071/e2/new (PROP-071 の新 BIO の engine 2)、new = data/processed/p084/e2/pcl (+PCL、p084_e2.py)
  - arm は r150 だけ (本線)。new_mi (r250) の分岐は外した (本線の rank2 の key = metric_identity と score_key は MB116・E180 で list を
    1 つも変えない = PROP-071 §6.1 の parity)
  - 足した点: PROP-071 の gl_add/ice_add (新 BIO の候補) を両 arm に重ね、さらに +PCL で初めて候補になる文字列だけ GPU で点付け (stage gpu)
  - identity control: old:r150 の c19・xf・post = PROP-071 の再生の new:r150 の同じ段 (p071_variants.parquet)
  - 対象 = engine 2 の list が old と new で違う分子 + 対照 12/panel
出力: data/processed/p084/g0/<panel>/・experiments/evidence/p084-u7/ (per_molecule.parquet に pcl_only・final_changed を残す)
usage: p071_replay.py と同じ (--stage cands / gpu / replay / score)
"""
import argparse, contextlib, copy, functools, gc, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p070_gate0 as G  # noqa: E402

OUT = os.path.join(ROOT, 'data/processed/p084/g0')
EV = os.path.join(ROOT, 'experiments/evidence/p084-u7')
E2D = {'old': os.path.join(ROOT, 'data/processed/p071/e2/new'), 'new': os.path.join(ROOT, 'data/processed/p084/e2/pcl')}
P71 = {'mb116': os.path.join(ROOT, 'data/processed/p071/g0/mb116'), 'e180_400': os.path.join(ROOT, 'data/processed/p071/g0/e180_400'),
       'e180_rest1172': os.path.join(ROOT, 'data/processed/p071/g0_v2/e180_rest1172')}
WK = G.WK
N_CTRL = 12
# やり直した panel の置き場 (前の出力は残す): e180_rest1172 は BASE の文字列の選び方 (align_base) を直した版を g0_v2 に
REDO = {}


def pdir(panel):
    return os.path.join(REDO.get(panel, OUT), panel)
ARMS = [('old', 'r150'), ('new', 'r150')]


def _mods():
    sys.path.insert(0, os.path.join(G.ASSET, 'casmi26-v3-models/code'))
    sys.path.append(os.path.join(G.ASSET, 'casmi26-iceberg'))
    sys.path.append(os.path.join(G.ASSET, 'casmi26-glacier'))
    from casmi import chem
    import fuse as ice_fuse, gl_fuse
    if not hasattr(chem.score_key, 'cache_info'):
        chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)   # 再生だけの memo (値は変わらない)
    return chem, ice_fuse, gl_fuse


def targets(panel):
    import numpy as np, pandas as pd
    a, b = eng('old', panel), eng('new', panel)
    assert set(a) == set(b) and len(a), panel
    tgt = sorted(m for m in a if a[m]['keys'] != b[m]['keys'])
    rest = sorted(m for m in a if a[m]['keys'] == b[m]['keys'])
    ctrl = sorted(np.random.default_rng(84).choice(rest, size=min(N_CTRL, len(rest)), replace=False).tolist()) if rest else []
    return tgt, ctrl


def eng(arm, panel):
    return json.load(open(os.path.join(E2D[arm], panel, 'eng_lists.json')))


def _form_fn():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    @functools.lru_cache(maxsize=None)
    def f(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    return f


def align_base(BASE, PC, panel, mids, chem):
    """BASE の文字列を本線の系譜 (p059 の v4) にそろえる (BIO・ENG とは無関係、両 arm 共通)。
    p070_gate0.build_base は同じ key の文字列が複数あると辞書順で選ぶ。e180_rest1172 の 2 分子では、昇格する PubChem の 1 位と
    engine 1 の候補が同じ score_key で文字列が違い (片方は [CH] を含む表記)、辞書順だと PubChem 側の文字列が BASE に入って cell 17 で
    重複除去され、本線の系譜 (p046・p059 の再生とも、v4 に両方の文字列が残る) とずれる。v4 にある同じ key の文字列のうち
    PubChem list に無いものを BASE の文字列として優先する。"""
    v59 = G.p059_v4(panel)
    n = 0
    for m in mids:
        smis, keys = list(BASE[m][0]), BASE[m][1]
        pcs = set((PC.get(m) or {}).get('pc') or [])
        alt = {}
        for x in v59[m].split(';'):
            if x and x != 'CCO':
                alt.setdefault(chem.score_key(x), []).append(x)
        for i, (sm, k) in enumerate(zip(smis, keys)):
            c = [x for x in alt.get(k, []) if x not in pcs]
            if len(alt.get(k, [])) > 1 and c and sm not in c:
                smis[i] = c[0]; n += 1
        BASE[m] = (smis,) + tuple(BASE[m][1:])
    return n


def ice_union(BASE, PC, ENG, mids, ice_fuse, form):
    """cell 15 (code 9) の ICE/GL の候補 (BASE_ICE=False → engine 2 の和集合 + PubChem list) を再現。"""
    cands = {}
    for m in mids:
        c = []
        e = ENG.get(str(m))
        if e and e.get('smiles'):
            bs, bk = list(BASE[m][0][:G.TOPN]), set(BASE[m][1][:G.TOPN])
            bf = [form(s) for s in bs]
            es = [s for s, k in zip(e['smiles'][:40], e['keys'][:40]) if k not in bk]
            c = list(dict.fromkeys(c + ice_fuse.ice_candidates(bs + es, bf + [form(s) for s in es], len(bs) + len(es))))
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < G.LIB_TAU:
            c = list(dict.fromkeys(c + ice_fuse.ice_candidates(p['pc'], [form(x) for x in p['pc']], 25)))
        if c:
            cands[m] = c
    return cands


def stage_cands(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    chem, ice_fuse, _ = _mods()
    form = _form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        work = G.PANELS[panel]
        wk = os.path.join(ROOT, work, WK)
        tgt, ctrl = targets(panel)
        mids = tgt + ctrl
        BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
        PC = json.load(open(os.path.join(wk, 'pc_lists.json')))
        n_align = align_base(BASE, PC, panel, mids, chem)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
        C = {a: ice_union(BASE, PC, eng(a, panel), mids, ice_fuse, form) for a in ('old', 'new')}
        for name, D in (('gl', GL), ('ice', ICE)):       # PROP-071 で足した点 (新 BIO の候補) を重ねる = 本線の土台の点
            for m, d in _load_add(P71[panel], name).items():
                tgtd = D.setdefault(m, {})
                for c, v in d.items():
                    tgtd.setdefault(c, v)
        rep = dict(n=0, old_cand=0, old_not_scored_ice=0, old_not_scored_gl=0, mols_old_not_in_ice=[])
        miss_gl, miss_ice = {}, {}
        for m in mids:
            old = C['old'].get(m, [])
            si, sg = set(ICE.get(m) or {}), set(GL.get(m) or {})
            rep['n'] += 1; rep['old_cand'] += len(old)
            rep['old_not_scored_ice'] += sum(c not in si for c in old)
            rep['old_not_scored_gl'] += sum(c not in sg for c in old) if m in has_h else 0
            if old and not si:
                rep['mols_old_not_in_ice'].append(m)
            # 足すのは new で初めて候補になる文字列だけ (old の再現で点の無い候補は両 arm とも保存物のまま = 点なし)
            new = [c for c in C['new'].get(m, []) if c not in set(old)]
            g = [c for c in new if c not in sg]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GL.get(m) or {}).values())
            i = [c for c in new if c not in si]
            if i and not gl_any:
                miss_ice[m] = i
        od = pdir(panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_target=len(tgt), n_ctrl=len(ctrl), targets=tgt, controls=ctrl, smiles_source=src_n,
                    unresolved=unresolved, n_base_aligned=n_align, recon_old=rep,
                    new_cand=sum(len(v) for v in C['new'].values()),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p084 cands]', panel, json.dumps({k: v for k, v in meta.items() if k not in ('targets', 'controls', 'unresolved')}), flush=True)


def stage_gpu(panels):
    import pandas as pd
    _, ice_fuse, gl_fuse = _mods()
    for panel in panels:
        wk = os.path.join(ROOT, G.PANELS[panel], WK)
        od = pdir(panel)
        M = json.load(open(os.path.join(od, 'missing.json')))
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te = te[te.molecule_id.astype(str).isin(set(M['gl']) | set(M['ice']))]
        res = {}
        if M['gl']:
            items = ice_fuse.build_ice_input(te, M['gl'])
            items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
            items = [it for it in items if it['spectra']]
            out = gl_fuse.run_gl(os.path.join(G.ASSET, 'casmi26-glacier'), items, workdir=os.path.join(od, 'gl_add'), device='cuda',
                                 budget_s=1e6, site=os.path.join(wk, 'ice_site'), wheels=os.path.join(G.ASSET, 'casmi26-iceberg', 'wheels'))
            n = sum(len(v) for v in M['gl'].values()); got = sum(1 for d in out.values() for v in d.values() if v is not None)
            res['gl'] = dict(mols=len(items), cand=n, scored=got)
            assert got >= 0.9 * n, f'{panel}: GL の点が足りない {got}/{n}'
        if M['ice']:
            items = ice_fuse.build_ice_input(te, M['ice'])
            items = [it for it in items if it['spectra']]
            out = ice_fuse.run_ice(os.path.join(G.ASSET, 'casmi26-iceberg'), items, workdir=os.path.join(od, 'ice_add'), device='cuda',
                                   budget_s=1e6, site=os.path.join(wk, 'ice_site'))
            n = sum(len(it['cands']) for it in items); got = sum(1 for d in out.values() for v in d.values() if v is not None)
            res['ice'] = dict(mols=len(items), cand=n, scored=got)
        json.dump(res, open(os.path.join(od, 'gpu_meta.json'), 'w'), indent=1)
        print('[p084 gpu]', panel, res, flush=True)


def _load_add(od, name):
    p = os.path.join(od, f'{name}_add', f'{name}_out.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def replay_panel(panel, cells, workers):
    import numpy as np, pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from p068_r2 import r2_cell
    chem, ice_fuse, gl_fuse = _mods()
    t0 = time.time()
    work = G.PANELS[panel]
    od = pdir(panel)
    assert not os.path.exists(os.path.join(od, 'p084_variants.parquet')), f'{od} に出力が既にある'
    cm = json.load(open(os.path.join(od, 'cands_meta.json')))
    M = json.load(open(os.path.join(od, 'missing.json')))
    tgt, ctrl = cm['targets'], cm['controls']
    mids = tgt + ctrl
    te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
    assert te.molecule_id.astype(str).nunique() == len(mids)
    comp = os.path.join(od, 'comp')
    os.makedirs(comp, exist_ok=True)
    pd.DataFrame({'molecule_id': list(te.molecule_id.astype(str).unique()), 'smiles': 'CCO'}).to_csv(
        os.path.join(comp, 'sample_submission.csv'), index=False)
    wk = os.path.join(ROOT, work, WK)
    ENGS = {a: eng(a, panel) for a in ('old', 'new')}
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
    n_align = align_base(BASE, PC_RAW, panel, mids, chem)
    # 足した点 (new で増える候補) を保存物に重ねる。保存物と同じ文字列は上書きしない
    # 点の重ね方は arm ごと (2026-10-19 修正、U7 1 回目の identity 不一致 mb_OYLLIRIQZZWJCJ の原因): old = 保存物 ∪ PROP-071 の足した点
    # (= 本線の記録と同じ)、new = それ ∪ PROP-084 で足した点。PROP-084 で点を付けた候補が old の融合 list (v の 11 位など、本線の GL の
    # 対象外で点なし) にもあると、共通の dict では old の c19 の GL の並べ替えまで変わってしまう
    add = dict(gl=_load_add(od, 'gl'), ice=_load_add(od, 'ice'))
    add71 = dict(gl=_load_add(P71[panel], 'gl'), ice=_load_add(P71[panel], 'ice'))
    n_add = {}
    for name, D in (('gl', GL), ('ice', ICE)):
        k = 0
        for m, d in add71[name].items():
            tgtd = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tgtd:
                    tgtd[c] = v; k += 1
        n_add[name] = k
    SC = {'old': dict(gl=copy.deepcopy(GL), ice=copy.deepcopy(ICE))}
    for name, D in (('gl', GL), ('ice', ICE)):
        k = 0
        for m, d in add[name].items():
            tgtd = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tgtd:
                    tgtd[c] = v; k += 1
        n_add[name + '_p084'] = k
    SC['new'] = dict(gl=GL, ice=ICE)
    miss_after = dict(gl=sum(c not in (GL.get(m) or {}) for m, cs in M['gl'].items() for c in cs),
                      ice=sum(c not in (ICE.get(m) or {}) for m, cs in M['ice'].items() for c in cs))

    def _form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    for m in mids:
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < G.LIB_TAU:
            p['pc_form'] = [_form(x) for x in p['pc']]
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
    # omer v3 の metric key の rank2 (束ねる候補の記述)
    c14 = cells[14]
    ns0 = dict(__name__='__main__', chem=chem)
    exec(compile(c14[c14.index('from functools import lru_cache'):c14.index('def fuse2(')], 'p068_c14_identity', 'exec'), ns0)
    exec(compile(G.omer_rank2_src(), 'omer_e2r2', 'exec'), ns0)
    mkey = ns0['e2r2_make_key'](ns0['metric_identity'])
    fgc = cells[13]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    rows, meta = [], dict(panel=panel, n_target=len(tgt), n_ctrl=len(ctrl), smiles_source=src_n, unresolved=unresolved,
                          n_added_scores=n_add, missing_after_add=miss_after, n_base_aligned=n_align)
    cwd = os.getcwd(); os.chdir(od)
    try:
        for arm_e, arm_r in ARMS:
            arm = f'{arm_e}:{arm_r}'
            ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
                      ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=torch_stub, te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0,
                      CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay', IS_RERUN=True, _sig='p084-u7',
                      LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
                      SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
                      ICE_SCORES=copy.deepcopy(SC[arm_e]['ice']), GL_SCORES=copy.deepcopy(SC[arm_e]['gl']), ENG=copy.deepcopy(ENGS[arm_e]),
                      PC=copy.deepcopy(PC), BASE=copy.deepcopy(BASE), GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
                      ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
                      gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
            gl2_log.clear()
            c15 = cells[9]
            c17 = cells[11].replace(G.REL_OLD, f'(rel > {float(arm_r[1:])!r})')
            seq = [('v4', c17), ('c19', None), ('xf', cells[18]), ('r2', r2_cell('rank2')), ('post', cells[22])]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                exec(compile(c15[c15.index('def gl_of(m):'):], f'{arm}:c15', 'exec'), ns)
                for st, code in seq:
                    if st == 'c19':
                        exec(compile(fgc, f'{arm}:fg', 'exec'), ns)
                        code = cells[14]
                    exec(compile(code, f'{arm}:{st}', 'exec'), ns)
                    s = pd.read_csv('submission.csv')
                    rows += [(f'{arm}:{st}', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            L = log.getvalue()
            assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L, f'{panel} {arm}: except'
            meta[arm] = dict(merge=dict(ns['stats']), n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), r2=dict(ns['P68']),
                             gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                             gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)))
            print(f'[p084 g0] {panel} {arm}', json.dumps(dict(xf=meta[arm]['xf'].get('n_moved'), r2=meta[arm]['r2'].get('n_changed'),
                                                              gl2_missing_mol=len(meta[arm]['gl2_missing_mol']))), flush=True)
    finally:
        os.chdir(cwd)
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
    V71 = pd.read_parquet(os.path.join(P71[panel], 'p071_variants.parquet'))

    def dct(R, name):
        R = R[R.variant == name]
        return dict(zip(R.molecule_id.astype(str), R.smiles.astype(str)))
    ic = {}
    for st in ('v4', 'c19', 'xf', 'post'):
        r = dct(V71, f'new:r150:{st}')
        chk = [m for m in mids if m in r]
        bad = [m for m in chk if S[f'old:r150:{st}'][m] != r[m]]
        ic[f'old:r150:{st}'] = dict(n=len(chk), n_mismatch=len(bad), examples=bad[:5])
    meta['identity_control'] = ic
    meta['ctrl_arm_diff'] = {'new:r150': sum(S['new:r150:post'][m] != S['old:r150:post'][m] for m in ctrl)}
    meta['targets'] = tgt; meta['controls'] = ctrl
    meta['secs'] = round(time.time() - t0, 1)
    V.to_parquet(os.path.join(od, 'p084_variants.parquet'), index=False)
    json.dump(meta, open(os.path.join(od, 'p084_meta.json'), 'w'), indent=1, default=str)
    print(f'[p084 g0] {panel} done {meta["secs"]}s identity', json.dumps(ic), 'ctrl', meta['ctrl_arm_diff'], flush=True)
    assert not any(v['n_mismatch'] for v in ic.values()), ic


def stage_replay(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = G.nb_cells()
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
    VARS = ['old:r150', 'new:r150']
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))       # PROP-070 と同じ「E180 兄弟なし」の層
    # PCL でだけ engine 2 の pool に入る正解 (ledger p084-g0 と同じ規則)
    P = os.path.join(ROOT, 'data/processed')
    pcl = pd.read_parquet(os.path.join(P, 'p084/keys_pcl.parquet'))
    coco = pd.read_parquet(os.path.join(P, 'p071/db/keys_coco.parquet')); bio = pd.read_parquet(os.path.join(P, 'p071/db/keys_new.parquet'))
    cob = set(coco.src_key) | set(bio.src_key)
    pcl_add_mk = set(pcl[~pcl.src_key.isin(cob)].mk.dropna())
    cob_mk = set(coco.mk.dropna()) | set(bio.mk.dropna())
    rows, summ, health = [], {}, {}
    for panel in panels:
        od = pdir(panel)
        meta = json.load(open(os.path.join(od, 'p084_meta.json')))
        assert not any(v['n_mismatch'] for v in meta['identity_control'].values()), meta['identity_control']
        health[panel] = {a: dict(xf=meta[a]['xf'], r2=meta[a]['r2'], merge=meta[a]['merge'], gl2_missing_cand=meta[a]['gl2_missing_cand'])
                         for a in ('old:r150', 'new:r150')}
        health[panel]['n_added_scores'] = meta['n_added_scores']; health[panel]['missing_after_add'] = meta['missing_after_add']
        V = pd.read_parquet(os.path.join(od, 'p084_variants.parquet'))
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
        truth = dict(zip(truth.molecule_id.astype(str), truth.key))
        tgt = list(meta['targets'])
        uniq = sorted({x for v in S for m in tgt for x in S[v][m].split(';') if x and x != 'CCO'})
        with ProcessPoolExecutor(workers) as ex:
            K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=32)))

        def keys_of(s):
            toks = dedupe_candidates([x for x in s.split(';') if x and x != 'CCO'], 25)
            return [K.get(g) or metric_key(g) for g in toks]

        def rank_of(s, tk):
            L = keys_of(s)
            return L.index(tk) + 1 if tk in L else 26
        for m in tgt:
            d = dict(panel=panel, molecule_id=m, truth_key=truth[m])
            for v in VARS:
                for st in ('c19', 'xf', 'post'):
                    d[f'{v}:{st}'] = rank_of(S[f'{v}:{st}'][m], truth[m])
            d['top1_changed'] = keys_of(S['old:r150:post'][m])[:1] != keys_of(S['new:r150:post'][m])[:1]
            d['final_changed'] = keys_of(S['old:r150:post'][m]) != keys_of(S['new:r150:post'][m])     # 公式 key の 25 本 (順も) が変わる
            d['pcl_only'] = (truth[m] in pcl_add_mk) and (truth[m] not in cob_mk)
            d['sib'] = bool(is_sib.get(m, False)) if panel != 'mb116' else None
            rows.append(d)
    R = pd.DataFrame(rows)
    pep = {}
    if 'mb116' in panels:
        tmb = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/mb116/truth.parquet'))
        from rdkit import Chem
        pep = {str(m): bool(is_peptide(Chem.MolFromSmiles(s))) for m, s in zip(tmb.molecule_id, tmb.smiles)}
    n_panel = {'mb116': 116, 'e180_400': 400, 'e180_rest1172': 1172}
    rr = lambda r: (1.0 / r) if r <= 25 else 0.0

    def block(sub, n, a='old:r150', b='new:r150', st='post'):
        x = sub[f'{a}:{st}'].map(rr).values; y = sub[f'{b}:{st}'].map(rr).values
        d = y - x
        full_a = np.concatenate([x, np.zeros(n - len(x))]); full_b = np.concatenate([y, np.zeros(n - len(y))])
        lo_hi = paired_delta_ci(full_a, full_b)[1] if len(full_a) > 1 else (np.nan, np.nan)
        full_d = full_b - full_a
        return dict(n_panel=n, n_engine2_changed=len(sub), delta=round(float(d.sum() / n), 5), up=int((d > 1e-12).sum()),
                    down=int((d < -1e-12).sum()), top1_gain=int(((sub[f'{a}:{st}'] != 1) & (sub[f'{b}:{st}'] == 1)).sum()),
                    top1_loss=int(((sub[f'{a}:{st}'] == 1) & (sub[f'{b}:{st}'] != 1)).sum()),
                    ci=[round(float(v), 5) for v in lo_hi], n_touched=int(sub.final_changed.sum()),
                    frac_touched=round(float(sub.final_changed.sum() / n), 4), sd_per_mol=round(float(full_d.std(ddof=1)), 5),
                    n_pcl_only=int(sub.pcl_only.sum()))
    groups = {p: (R[R.panel == p], n_panel[p]) for p in panels}
    if all(p in panels for p in ('e180_400', 'e180_rest1172')):
        groups['E180_1572'] = (R[R.panel.str.startswith('e180')], 1572)
        n_sib = sum(bool(v) for k, v in is_sib.items())
        groups['E180_nosib'] = (R[R.panel.str.startswith('e180') & (R.sib == False)], 1572 - n_sib)  # noqa: E712
    if pep:
        groups['MB116_nonpeptide'] = (R[(R.panel == 'mb116') & ~R.molecule_id.map(pep).fillna(False).astype(bool)], sum(not v for v in pep.values()))
    for g, (sub, n) in groups.items():
        summ[g] = {'post': block(sub, n), 'c19': block(sub, n, st='c19'), 'xf': block(sub, n, st='xf'),
                   'top1_list_changed': int(sub.top1_changed.sum())}
        print('[p084 score]', g, json.dumps(summ[g]['post']), flush=True)
    # §3.1 の規則 (LB の前に固定): 拒否 = 拒否の層で 触った ≥ 10 ∧ CI 上端 < 0。区分 = SD ≥ 0.075 (E180 1,572 か MB116) なら大、両方小なら触った割合 > 20% で大
    rej = {g: dict(n_touched=summ[g]['post']['n_touched'], ci_hi=summ[g]['post']['ci'][1],
                   reject=bool(summ[g]['post']['n_touched'] >= 10 and summ[g]['post']['ci'][1] < 0))
           for g in ('MB116_nonpeptide', 'E180_nosib') if g in summ}
    sd = {g: summ[g]['post']['sd_per_mol'] for g in ('E180_1572', 'mb116') if g in summ}
    fr = {g: summ[g]['post']['frac_touched'] for g in ('E180_1572', 'mb116') if g in summ}
    size = 'large' if any(v >= 0.075 for v in sd.values()) else ('large' if any(v > 0.20 for v in fr.values()) else 'small')
    summ['_rule_3_1'] = dict(reject=rej, any_reject=any(v['reject'] for v in rej.values()), sd=sd, frac_touched=fr, size=size)
    summ['_health'] = health
    print('[p084 rule]', json.dumps(summ['_rule_3_1']), flush=True)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    json.dump(summ, open(os.path.join(EV, 'u7.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['cands', 'gpu', 'replay', 'score'], required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    panels = a.panel or list(G.PANELS)
    dict(cands=stage_cands, gpu=stage_gpu, replay=stage_replay, score=stage_score)[a.stage](panels)
