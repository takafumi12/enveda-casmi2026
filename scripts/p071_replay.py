"""PROP-071 gate 0 (全段の部分再生、記述): engine 2 の BIO を old (prvsiyan) → new (sergiomalv) にしたとき、本線 p068 の
cell 15 後半 → cell 17 → fraggap → cell 19 (融合) → XF → rank2 → stereo 除去 を通した最終 list で、正解の順位・1 位・MRR の変化を数える。
PROP-070 の部分再生 (scripts/p070_gate0.py) を import して同じ BASE・PC・ICE/GL の保存物を使い、ENG だけを arm で替える。

engine 2 の list は cell 15 の ICE/GL の入力 (ICE_UNION) にも入る → new で増える候補には保存物の点が無い。
  stage cands (CPU, .venv_fwd): cell 15 の ICE_UNION の候補の作り方を old / new の ENG で再現し、old の候補が保存物の点の候補に
               含まれること (再現の確認) と、new で足りない候補 (GL: [M+H]+ のある分子、ICE: GL の無い分子だけ = cell 19 で ICE が効く分子) を数える
  stage gpu  (GPU, .venv_fwd): 足りない候補だけ GL ([M+H]+ の spectrum、本線と同じ) と ICE を p042 と同じ runner・site で点付け
  stage replay (CPU, .venv_fwd): arm = {old, new} × {r250 (本線), r150 (PROP-070 採用後の土台)} + new_mi (new:r250 の XF 後に omer v3 の
               metric key の rank2)。ICE/GL = 保存物 ∪ 足した点 (両 arm 共通)。XF の 2 回目の GL は p062 G0-1b の保存物 (無い候補は None)
               identity control: old:r250 の各段 = p059 v4 / p060 fg / p064 fg+xf:pre / p068 rank2:pre・post、old:r150:post = p070 r150:post
  stage score (CPU, .venv = 公式 rdkit 2026.3.3): casmi.metric の key で正解の順位、panel 全体の paired Δ (触らない分子は 0)
対象 = engine 2 の list が old と new で違う分子 (`experiments/evidence/p071-gate0/e2_per_molecule.parquet`) + 対照 12/panel
出力: data/processed/p071/g0/<panel>/・experiments/evidence/p071-gate0/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p071_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage replay
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_replay.py --stage score
"""
import argparse, contextlib, copy, functools, gc, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p070_gate0 as G  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_FM = _p132_load('fwdmods')

OUT = os.path.join(ROOT, 'data/processed/p071/g0')
EV = os.path.join(ROOT, 'experiments/evidence/p071-gate0')
E2 = os.path.join(ROOT, 'data/processed/p071/e2')
WK = G.WK
N_CTRL = 12
# やり直した panel の置き場 (前の出力は残す): e180_rest1172 は BASE の文字列の選び方 (align_base) を直した版を g0_v2 に
REDO = {'e180_rest1172': os.path.join(ROOT, 'data/processed/p071/g0_v2')}


def pdir(panel):
    return os.path.join(REDO.get(panel, OUT), panel)
ARMS = [('old', 'r250'), ('new', 'r250'), ('old', 'r150'), ('new', 'r150')]


def _mods():
    return _FM.mods(G.ASSET)   # PROP-132 R1: src/casmi/fwdmods.mods


def targets(panel):
    import numpy as np, pandas as pd
    D = pd.read_parquet(os.path.join(EV, 'e2_per_molecule.parquet'))
    D = D[D.panel == panel]
    assert len(D), panel
    tgt = sorted(D[D.changed].molecule_id.astype(str))
    rest = sorted(D[~D.changed].molecule_id.astype(str))
    ctrl = sorted(np.random.default_rng(71).choice(rest, size=min(N_CTRL, len(rest)), replace=False).tolist())
    return tgt, ctrl


def eng(arm, panel):
    return json.load(open(os.path.join(E2, arm, panel, 'eng_lists.json')))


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
        print('[p071 cands]', panel, json.dumps({k: v for k, v in meta.items() if k not in ('targets', 'controls', 'unresolved')}), flush=True)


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
        print('[p071 gpu]', panel, res, flush=True)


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
    assert not os.path.exists(os.path.join(od, 'p071_variants.parquet')), f'{od} に出力が既にある'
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
    ENG42 = json.load(open(os.path.join(wk, 'eng_lists.json')))
    assert all(ENGS['old'][m] == ENG42[m] for m in mids), 'old の eng_lists が p042 と違う'
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
    n_align = align_base(BASE, PC_RAW, panel, mids, chem)
    # 足した点 (new で増える候補) を保存物に重ねる。保存物と同じ文字列は上書きしない
    add = dict(gl=_load_add(od, 'gl'), ice=_load_add(od, 'ice'))
    n_add = {}
    for name, D in (('gl', GL), ('ice', ICE)):
        k = 0
        for m, d in add[name].items():
            tgtd = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tgtd:
                    tgtd[c] = v; k += 1
        n_add[name] = k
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
                      CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay', IS_RERUN=True, _sig='p071-gate0',
                      LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
                      SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
                      ICE_SCORES=copy.deepcopy(ICE), GL_SCORES=copy.deepcopy(GL), ENG=copy.deepcopy(ENGS[arm_e]),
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
                    if st == 'xf' and arm == 'new:r250':
                        xf_rows = list(zip(s.molecule_id.astype(str), s.smiles.astype(str)))
            L = log.getvalue()
            assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L, f'{panel} {arm}: except'
            meta[arm] = dict(merge=dict(ns['stats']), n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), r2=dict(ns['P68']),
                             gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                             gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)))
            if arm == 'new:r250':      # 束ねる候補: XF 後に omer v3 の e2r2_row (metric key) → stereo 除去
                out, tg = [], {}
                for m, s in xf_rows:
                    e = ENGS['new'].get(m) or {}
                    new, tag, _ = ns0['e2r2_row'](s.split(';'), e.get('smiles') or [], mkey)
                    tg[tag] = tg.get(tag, 0) + 1
                    out.append((m, ';'.join(new)))
                pd.DataFrame(out, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
                rows += [('new_mi:r250:r2', m, s) for m, s in out]
                nsp = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, chem=chem, _Ch2=Chem)
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(cells[22], f'{panel}:mi:post', 'exec'), nsp)
                s2 = pd.read_csv('submission.csv')
                rows += [('new_mi:r250:post', str(m), str(x)) for m, x in zip(s2.molecule_id, s2.smiles)]
                meta['new_mi_tags'] = tg
            print(f'[p071 g0] {panel} {arm}', json.dumps(dict(xf=meta[arm]['xf'].get('n_moved'), r2=meta[arm]['r2'].get('n_changed'),
                                                              gl2_missing_mol=len(meta[arm]['gl2_missing_mol']))), flush=True)
    finally:
        os.chdir(cwd)
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
    V60 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p060/local', panel, 'p060_variants.parquet'))
    V64 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet'))
    V68 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p068/g0', panel, 'p068_variants.parquet'))
    V70 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p070/g0', panel, 'p070_variants.parquet'))
    v59 = G.p059_v4(panel)

    def dct(R, name):
        R = R[R.variant == name]
        return dict(zip(R.molecule_id.astype(str), R.smiles.astype(str)))
    r150 = dct(V70, 'r150:post')
    r250post = dct(V68, 'rank2:post')
    refs = {'old:r250:v4': v59, 'old:r250:c19': dct(V60, 'fg'), 'old:r250:xf': dct(V64, 'fg+xf:pre'),
            'old:r250:r2': dct(V68, 'rank2:pre'), 'old:r250:post': r250post,
            'old:r150:post': {m: r150.get(m, r250post[m]) for m in mids}}
    ic = {}
    for st, r in refs.items():
        bad = [m for m in mids if S[st][m] != r[m]]
        ic[st] = dict(n=len(mids), n_mismatch=len(bad), examples=bad[:5])
    meta['identity_control'] = ic
    meta['ctrl_arm_diff'] = {a: sum(S[f'{a}:post'][m] != S['old:r250:post'][m] for m in ctrl) for a in ('new:r250',)}
    meta['targets'] = tgt; meta['controls'] = ctrl
    meta['secs'] = round(time.time() - t0, 1)
    V.to_parquet(os.path.join(od, 'p071_variants.parquet'), index=False)
    json.dump(meta, open(os.path.join(od, 'p071_meta.json'), 'w'), indent=1, default=str)
    print(f'[p071 g0] {panel} done {meta["secs"]}s identity', json.dumps(ic), 'ctrl', meta['ctrl_arm_diff'], flush=True)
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
    VARS = ['old:r250', 'new:r250', 'old:r150', 'new:r150', 'new_mi:r250']
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))       # PROP-070 と同じ「E180 兄弟なし」の層
    rows, summ, excluded = [], {}, {}
    for panel in panels:
        od = pdir(panel)
        meta = json.load(open(os.path.join(od, 'p071_meta.json')))
        assert not any(v['n_mismatch'] for v in meta['identity_control'].values()), meta['identity_control']
        bad = []
        excluded[panel] = bad
        V = pd.read_parquet(os.path.join(od, 'p071_variants.parquet'))
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
        truth = dict(zip(truth.molecule_id.astype(str), truth.key))
        tgt = [m for m in meta['targets'] if m not in bad]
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
            d = dict(panel=panel, molecule_id=m)
            for v in VARS:
                for st in ('c19', 'xf', 'post') if v != 'new_mi:r250' else ('post',):
                    d[f'{v}:{st}'] = rank_of(S[f'{v}:{st}'][m], truth[m])
            d['top1_changed'] = S['old:r250:post'][m].split(';')[:1] != S['new:r250:post'][m].split(';')[:1]
            d['final_changed'] = keys_of(S['old:r250:post'][m]) != keys_of(S['new:r250:post'][m])     # 公式 key の 25 本 (順も) が変わる
            d['final_changed_r150'] = keys_of(S['old:r150:post'][m]) != keys_of(S['new:r150:post'][m])
            d['sib'] = bool(is_sib.get(m, False)) if panel != 'mb116' else None
            rows.append(d)
    R = pd.DataFrame(rows)
    pep = {}
    if 'mb116' in panels:
        tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/mb116/truth.parquet'))
        from rdkit import Chem
        pep = {str(m): bool(is_peptide(Chem.MolFromSmiles(s))) for m, s in zip(tm.molecule_id, tm.smiles)}
    n_panel = {'mb116': 116, 'e180_400': 400, 'e180_rest1172': 1172}
    rr = lambda r: (1.0 / r) if r <= 25 else 0.0

    def block(sub, n, a, b, st='post'):
        x = sub[f'{a}:{st}'].map(rr).values; y = sub[f'{b}:{st}'].map(rr).values
        d = y - x
        full_a = np.concatenate([x, np.zeros(n - len(x))]); full_b = np.concatenate([y, np.zeros(n - len(y))])
        lo_hi = paired_delta_ci(full_a, full_b)[1] if len(full_a) > 1 else (np.nan, np.nan)
        return dict(n_panel=n, n_touched=len(sub), delta=round(float(d.sum() / n), 4), up=int((d > 1e-12).sum()),
                    down=int((d < -1e-12).sum()), top1_gain=int(((sub[f'{a}:{st}'] != 1) & (sub[f'{b}:{st}'] == 1)).sum()),
                    top1_loss=int(((sub[f'{a}:{st}'] == 1) & (sub[f'{b}:{st}'] != 1)).sum()),
                    ci=[round(float(v), 5) for v in lo_hi], n_final_changed=int(sub['final_changed' if 'r150' not in a else 'final_changed_r150'].sum()))
    groups = {p: (R[R.panel == p], n_panel[p]) for p in panels}
    if all(p in panels for p in ('e180_400', 'e180_rest1172')):
        groups['E180_1572'] = (R[R.panel.str.startswith('e180')], 1572)
        n_sib = sum(bool(v) for k, v in is_sib.items())
        groups['E180_nosib'] = (R[R.panel.str.startswith('e180') & (R.sib == False)], 1572 - n_sib)  # noqa: E712
    if pep:
        groups['MB116_nonpeptide'] = (R[(R.panel == 'mb116') & ~R.molecule_id.map(pep).fillna(False).astype(bool)], sum(not v for v in pep.values()))
    for g, (sub, n) in groups.items():
        summ[g] = {'swap_on_r250': block(sub, n, 'old:r250', 'new:r250'),
                   'swap_on_r250_c19': block(sub, n, 'old:r250', 'new:r250', 'c19'),
                   'swap_on_r250_xf': block(sub, n, 'old:r250', 'new:r250', 'xf'),
                   'swap_on_r150': block(sub, n, 'old:r150', 'new:r150'),
                   'swap_plus_mi_on_r250': block(sub, n, 'old:r250', 'new_mi:r250'),
                   'mi_given_swap': block(sub, n, 'new:r250', 'new_mi:r250'),
                   'top1_list_changed': int(sub.top1_changed.sum())}
        print('[p071 score]', g, json.dumps(summ[g]), flush=True)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    summ['_identity_excluded'] = excluded
    json.dump(summ, open(os.path.join(EV, 'g0.json'), 'w'), indent=1)


_p132_guard(__name__, {'_mods'})   # pdir は外から書かれる (凍結の側) ので元に残す

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['cands', 'gpu', 'replay', 'score'], required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    panels = a.panel or list(G.PANELS)
    dict(cands=stage_cands, gpu=stage_gpu, replay=stage_replay, score=stage_score)[a.stage](panels)
