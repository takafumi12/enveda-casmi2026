"""PROP-070 gate 0 (記述、CPU のみ): 攻めの本線 p068 の PubChem 昇格 (p4) の条件 rel > 250 を rel > 150 (感度 rel > 100) に下げたとき、
cell 15 の後半 → cell 17 (昇格) → fraggap → cell 19 (融合) → XF (PROP-062) → rank2 (PROP-068) → stereo 除去 を通した最終 list で
「新たに昇格する分子」「1 位の正解を落とす数」「得 (4 位 → 1 位など)」「paired Δ」を panel 別に数える。
triage (`p058-d1016` の rel150_touch_count) が数えていない融合での拒否・cell 15 後の 1 位のずれ・XF/rank2 との重なりを含む。

stage replay (.venv_fwd = 主 rdkit 2025.3.6):
  - 対象 = p046 の再生の diag で lib_max < 0.9 ∧ PubChem list あり ∧ 未昇格 ∧ 100 < rel ≤ 250 の分子 (+ 対照として未対象の分子を最大 12)。
    段はすべて分子ごとに独立 (PROP-061 の部分再生と同じ型) なので、対象だけの test・sample_submission で回す
  - BASE・PC は p046_replay と同じ作り方 (PROP-042 の作業 dir + PROP-033 routes)。cell の文字列は提出 NB (casmi26-p068-src) から:
    code 9 の後半 (cell 15)・code 11 (cell 17、`(rel > 250.0)` の閾値だけ arm で替える)・code 13 (fraggap)・code 14 (cell 19)・
    code 18 (XF)・rank2 は p068_r2.r2_cell('rank2') (gate 0 と提出の parity 済み)・code 22 (stereo 除去)
  - XF の 2 回目の GL は GPU を回さず PROP-062 G0-1b の保存物を読む。保存物に無い候補は None (XF は動かさない側) にして件数を記録
  - identity control (arm r250): cell 17 = p046 の A+p4:v4、cell 19 = p060 の fg、XF = p064 の fg+xf:pre、rank2 = p068 g0 の rank2:pre、post = rank2:post
stage score (.venv = 公式 rdkit 2026.3.3、casmi.metric の key): 段ごとの正解の順位・損得の分解・panel 全体の paired Δ・層・D(f)
stage mi (.venv_fwd): 束ねる候補 = rank2 の key を metric_identity に (公開 omerfarukmerey v3 の e2r2_row を逐語で) を r250・r150 の XF 後に当てる
出力: data/processed/p070/g0/<panel>/・experiments/evidence/p070-gate0/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_gate0.py --stage replay [--panel mb116]
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p070_gate0.py --stage score
"""
import argparse, contextlib, copy, functools, gc, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PANELS = {'mb116': 'data/processed/p042/local/mb116',
          'e180_400': 'data/processed/p042/local/e180_400_ref',
          'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
OUT = os.path.join(ROOT, 'data/processed/p070/g0')
EV = os.path.join(ROOT, 'experiments/evidence/p070-gate0')
NB68 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p068-src/casmi26-p068.ipynb')
OMER = os.path.join(ROOT, 'data/external/pub_weekly/omerfarukmerey__casmi26-v7c-cc-by-chebi-engine-2-rank-2/v3.ipynb')
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_FM = _p132_load('fwdmods')   # engine・ICE・GL の読み込み (src/casmi/fwdmods.py)
ASSET, WK = _FM.ASSET, _FM.WK
ARMS = {'r250': 250.0, 'r150': 150.0, 'r100': 100.0}
STAGES = ('v4', 'c19', 'xf', 'r2', 'post')
REL_OLD = '(rel > 250.0)'
LIB_TAU, REL_TH, TOPN = 0.9, 600.0, 60
N_CTRL = 12


def nb_cells():
    nb = json.load(open(NB68))
    cells = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(cells) == 24, len(cells)
    tags = {9: '# --- CLAW FIX', 11: '# [PROP-033 置換 A+p4', 13: '# [PROP-060 追加: fraggap', 14: '# [PROP-042 置換: cell 19',
            18: '# [PROP-062 追加 (採点経路)]', 22: '# [PROP-026 追加] 採点経路の唯一の改変'}
    for i, t in tags.items():
        assert cells[i].startswith(t), (i, cells[i][:60])
    assert cells[11].count(REL_OLD) == 1
    from p062_make_nb import XF
    assert cells[18] == XF, 'NB の XF セルが p062_make_nb.XF と違う'
    return cells


def omer_rank2_src():
    nb = json.load(open(OMER))
    cs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    c = [x for x in cs if 'def e2r2_row' in x]
    assert len(c) == 1
    c = c[0]
    return c[c.index('def e2r2_make_key'):c.index('def _e2r2_apply')]


# ------------------------------------------------------------------------------------------------ replay
def _sk(s):
    from casmi import chem
    try:
        return s, chem.score_key(s)
    except Exception:
        return s, None


def p059_v4(panel):
    """本線の系譜の cell 17 の出力 (= p060 の再生の入力): p059 の再生の diag の cands の先頭 n_v 本 (p060_parts と同じ復元)"""
    import pandas as pd
    D = pd.read_parquet(os.path.join(ROOT, 'data/processed/p059/local', panel, WK, 'p059_diag.parquet'))
    out = {}
    for r in D.itertuples():
        cs = [x for x in str(r.cands).split(';') if x] if r.cands else []
        assert len(cs[:r.n_v]) == r.n_v, r.molecule_id
        out[str(r.molecule_id)] = ';'.join(cs[:r.n_v]) if r.n_v else 'CCO'
    return out


def build_base(panel, work, mids, workers, chem):
    """p046_replay.run_panel の BASE の作り方を対象分子に絞って (key → SMILES: ICE/GL の候補 → v2 pool → 変種の最終 list)。"""
    import pandas as pd
    from multiprocessing import Pool
    wk = os.path.join(ROOT, work, WK)
    ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
    GL = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
    ref = pd.read_parquet(os.path.join(wk, 'p042_variants.parquet'))
    ref = ref[ref.molecule_id.astype(str).isin(mids)]
    routes = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p033-parts', f'routes_{panel}.parquet'))
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    cand = {m: set(ICE.get(m, {}) or {}) | set(GL.get(m, {}) or {}) for m in mids}
    v59 = p059_v4(panel)
    fin = [x for m in mids for x in v59[m].split(';') if x and x != 'CCO']      # 本線の系譜 (p059 → p060 → p064 → p068) の文字列を先頭に
    fin += [x for s in ref.smiles for x in str(s).split(';') if x and x != 'CCO']
    if panel.startswith('e180'):
        v33 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/local/e180_all1572_variants.parquet'), columns=['molecule_id', 'smiles'])
        fin += [x for s in v33[v33.molecule_id.astype(str).isin(mids)].smiles for x in str(s).split(';') if x and x != 'CCO']
    uniq = sorted(set([s for c in cand.values() for s in c] + fin))
    with Pool(workers) as P:
        km = dict(P.map(_sk, uniq, chunksize=32))
    base_keys = {k for m in mids for k in routes.at[m, 'base']}
    pool = pd.read_parquet(os.path.join(ASSET, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'smiles'])
    pool = pool[pool.key.isin(base_keys)].drop_duplicates('key').set_index('key').smiles.to_dict()
    glob_k = {}
    for s in fin:
        k = km.get(s)
        if k:
            glob_k.setdefault(k, s)
    src_n = dict(cand=0, pool=0, final=0, missing=0)
    BASE, unresolved = {}, []
    # 同じ key に SMILES が 2 つ以上ある候補 (e180_rest1172 で 83 件) は、過去の再生が set の順 (hash seed 依存) で選んでいた。
    # 文字列の選び方で GL の点の引き当てと list の文字列が変わる (key は同じ)。p046 と p059 の再生の v4 も 5 分子で文字列が違う
    # (e180_400 1・rest1172 4、うち 2 は p046 が仮の SMILES で埋めた分子) ので、基準 = 本線の系譜の p059 の v4 の文字列を最優先、次に p046
    V46 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p046/replay', panel, 'p046_variants.parquet'))
    V46 = V46[V46.molecule_id.astype(str).isin(mids)]
    p46 = {}
    for m, s in zip(V46.molecule_id.astype(str), V46.smiles):
        p46.setdefault(m, set()).update(str(s).split(';'))
    p59 = {m: set(v59[m].split(';')) for m in mids}
    for m in mids:
        loc = {}
        for s in sorted(cand[m], key=lambda x: (x not in p59[m], x not in p46.get(m, ()), x)):
            k = km.get(s)
            if k:
                loc.setdefault(k, s)
        smis, keys = [], []
        for k in routes.at[m, 'base']:
            if k in loc:
                s = loc[k]; src_n['cand'] += 1
            elif k in pool:
                s = pool[k]; src_n['pool'] += 1
            elif k in glob_k:
                s = glob_k[k]; src_n['final'] += 1
            else:                      # p046_replay と同じ既知の欠け (engine 1 の生成構造)。枠だけ占める仮の SMILES
                src_n['missing'] += 1
                unresolved.append(dict(molecule_id=m, key=k, pos=len(smis) + 1))
                s = 'C' * (40 + len(unresolved))
            smis.append(s); keys.append(k)
        BASE[m] = (smis, keys, float(routes.at[m, 'lib_max']), [0.0] * len(smis), [''] * len(smis))
    assert src_n['missing'] <= 5, (src_n, unresolved[:5])
    return BASE, ICE, GL, src_n, unresolved


def replay_panel(panel, work, cells, workers):
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
    sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
    sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
    from casmi import chem
    import fuse as ice_fuse, gl_fuse
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from p068_r2 import r2_cell
    if not hasattr(chem.score_key, 'cache_info'):
        chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)   # 再生だけの memo (値は変わらない)
    t0 = time.time()
    od = os.path.join(OUT, panel)
    os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'p070_variants.parquet')):
        # 上書きは、前の出力が identity control 不一致で invalid だったときだけ許す (退避の写しは logs/ に)
        old = json.load(open(os.path.join(od, 'p070_meta.json')))
        assert any(v['n_mismatch'] for v in old['identity_control'].values()), f'{od} に有効な出力が既にある'
        import shutil
        shutil.copyfile(os.path.join(od, 'p070_meta.json'), os.path.join(OUT, '..', 'logs', f'invalid_meta_{panel}.json'))
        print(f'[p070 g0] {panel}: identity 不一致の前の出力を上書き', flush=True)
    D = pd.read_parquet(os.path.join(ROOT, 'data/processed/p046/replay', panel, 'p046_diag.parquet'))
    D['molecule_id'] = D.molecule_id.astype(str)
    el = D[(D.lib_max < LIB_TAU) & (D.n_pc > 0) & (~D.promoted)]
    tgt = sorted(el[(el.rel > 100.0) & (el.rel <= 250.0)].molecule_id)
    rest = sorted(set(D.molecule_id) - set(tgt))
    rng = np.random.default_rng(70)
    ctrl = sorted(rng.choice(rest, size=min(N_CTRL, len(rest)), replace=False).tolist())
    mids = tgt + ctrl
    te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
    assert te.molecule_id.astype(str).nunique() == len(mids)
    comp = os.path.join(od, 'comp')
    os.makedirs(comp, exist_ok=True)
    order = [m for m in te.molecule_id.astype(str).unique()]
    pd.DataFrame({'molecule_id': order, 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
    wk = os.path.join(ROOT, work, WK)
    ENG = json.load(open(os.path.join(ROOT, 'data/processed/p059/local', panel, WK, 'eng_lists.json')))
    ENG42 = json.load(open(os.path.join(wk, 'eng_lists.json')))
    assert all(ENG.get(m) == ENG42.get(m) for m in mids), 'p059 と p042 の eng_lists が対象分子で違う'
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    BASE, ICE, GL, src_n, unresolved = build_base(panel, work, mids, workers, chem)

    def _form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    for m in mids:
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < LIB_TAU:
            p['pc_form'] = [_form(x) for x in p['pc']]
    GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json')))
    gl2_log = []

    def fake_run_gl(pkg_dir, items, workdir='', **kw):      # 2 回目の GL = G0-1b の保存物。無い候補は None (XF は動かさない側)
        out = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            miss = [c for c in cs if c not in sv]
            gl2_log.append(dict(molecule_id=m, n_cand=len(cs), n_missing=len(miss), mol_missing=m not in GL2))
            out[m] = {c: sv.get(c) for c in cs}
        return out
    gl_mod = types.SimpleNamespace(**{k: getattr(gl_fuse, k) for k in dir(gl_fuse) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
              ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=torch_stub, te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0,
              CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay', IS_RERUN=True, _sig='p070-gate0',
              LIB_TAU=LIB_TAU, REL_TH=REL_TH, TOPN=TOPN, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
              SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE, GL_PKG='-', ICE_PKG='-',
              _Ch2=Chem, _CMF2=CalcMolFormula,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    c15 = cells[9]
    fgc = cells[13]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    rows, meta = [], dict(panel=panel, n_target=len(tgt), n_ctrl=len(ctrl), smiles_source=src_n, unresolved=unresolved)
    cwd = os.getcwd(); os.chdir(od)
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(c15[c15.index('def gl_of(m):'):], 'p068_c15_tail', 'exec'), ns)
        pc_after = {m: (ns['PC'].get(m) or {}).get('pc', [None])[:1] for m in mids}
        snap = {k: copy.deepcopy(ns[k]) for k in ('BASE', 'PC', 'ENG', 'ICE_SCORES', 'GL_SCORES')}
        for arm, th in ARMS.items():
            for k, v in snap.items():
                ns[k] = copy.deepcopy(v)
            gl2_log.clear()
            c17 = cells[11].replace(REL_OLD, f'(rel > {th!r})')
            seq = [('v4', c17), ('c19', None), ('xf', cells[18]), ('r2', r2_cell('rank2')), ('post', cells[22])]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                for st, code in seq:
                    if st == 'c19':
                        exec(compile(fgc, f'{arm}:fg', 'exec'), ns)
                        code = cells[14]
                    exec(compile(code, f'{arm}:{st}', 'exec'), ns)
                    s = pd.read_csv('submission.csv')
                    rows += [(f'{arm}:{st}', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                    if st == 'v4':
                        meta.setdefault(arm, {})['merge'] = dict(ns['stats'])
            L = log.getvalue()
            assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L, f'{panel} {arm}: except'
            meta[arm].update(n_c19_fail=int(ns['N_C19_FAIL']), xf=dict(ns['P62']), xf_moved=sorted(ns['P62_LISTS']),
                             r2=dict(ns['P68']), r2_changed=sorted(ns['P68_LISTS']),
                             gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                             gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)))
            print(f'[p070 g0] {panel} {arm}', json.dumps(dict(merge=meta[arm]['merge'], xf=meta[arm]['xf'].get('n_moved'),
                                                              r2=meta[arm]['r2'].get('n_changed'),
                                                              gl2_missing_mol=len(meta[arm]['gl2_missing_mol']))), flush=True)
    finally:
        os.chdir(cwd)
    V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
    # ---- identity control (arm r250 を既存の再生と分子ごとに文字列で)
    V60 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p060/local', panel, 'p060_variants.parquet'))
    V64 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet'))
    V68 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p068/g0', panel, 'p068_variants.parquet'))
    v59 = p059_v4(panel)
    V59 = pd.DataFrame({'variant': 'v4', 'molecule_id': list(v59), 'smiles': list(v59.values())})
    refs = {'v4': (V59, 'v4'), 'c19': (V60, 'fg'), 'xf': (V64, 'fg+xf:pre'), 'r2': (V68, 'rank2:pre'), 'post': (V68, 'rank2:post')}
    ic = {}
    for st, (R, name) in refs.items():
        r = dict(zip(R[R.variant == name].molecule_id.astype(str), R[R.variant == name].smiles.astype(str)))
        bad = [m for m in mids if S[f'r250:{st}'][m] != r[m]]
        ic[st] = dict(n=len(mids), n_mismatch=len(bad), examples=bad[:5])
    meta['identity_control'] = ic
    # 対照 (未対象) の分子は arm 間で全段一致
    meta['ctrl_arm_diff'] = {a: sum(S[f'{a}:post'][m] != S[f'r250:post'][m] for m in ctrl) for a in ARMS}
    meta['pc0_after_c15'] = {m: (pc_after[m][0] if pc_after[m] else None) for m in tgt}
    meta['pc0_raw'] = {m: ((PC_RAW.get(m) or {}).get('pc') or [None])[0] for m in tgt}
    meta['targets'] = tgt; meta['controls'] = ctrl
    meta['secs'] = round(time.time() - t0, 1)
    V.to_parquet(os.path.join(od, 'p070_variants.parquet'), index=False)
    json.dump(meta, open(os.path.join(od, 'p070_meta.json'), 'w'), indent=1, default=str)
    print(f'[p070 g0] {panel} done {meta["secs"]}s identity', json.dumps(ic), 'ctrl', meta['ctrl_arm_diff'], flush=True)
    assert not any(v['n_mismatch'] for v in ic.values()), ic
    assert not any(meta['ctrl_arm_diff'].values()), meta['ctrl_arm_diff']


def replay(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = nb_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for p in panels:
        replay_panel(p, PANELS[p], cells, workers)


# ------------------------------------------------------------------------------------------------ mi (束ねる候補)
def mi(panels):
    """rank2 の key を metric_identity に替えた版 (omer v3 の e2r2_row) を、XF 後の list (r250 は panel 全分子 = p068 g0 の base:pre、
    r150 は対象分子を p070 の r150:xf で置き換え) に当て、stereo 除去まで。score_key 版 (rank2:post / r150:post) との違いを数える。"""
    import numpy as np, pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6'
    from rdkit import Chem
    cells = nb_cells()
    c14 = cells[14]
    i0, i1 = c14.index('from functools import lru_cache'), c14.index('def fuse2(')
    sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
    from casmi import chem
    ns0 = dict(__name__='__main__', chem=chem)
    exec(compile(c14[i0:i1], 'p068_c14_identity', 'exec'), ns0)
    exec(compile(omer_rank2_src(), 'omer_e2r2', 'exec'), ns0)
    key = ns0['e2r2_make_key'](ns0['metric_identity'])
    post = cells[22]
    for panel in panels:
        od = os.path.join(OUT, panel)
        V68 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p068/g0', panel, 'p068_variants.parquet'))
        V70 = pd.read_parquet(os.path.join(od, 'p070_variants.parquet'))
        ENG = json.load(open(os.path.join(ROOT, 'data/processed/p059/local', panel, WK, 'eng_lists.json')))
        base_pre = V68[V68.variant == 'base:pre'][['molecule_id', 'smiles']].astype(str).reset_index(drop=True)
        r150_xf = dict(zip(*V70[V70.variant == 'r150:xf'][['molecule_id', 'smiles']].astype(str).values.T))
        rows, tags = [], {}
        cwd = os.getcwd(); os.chdir(od)
        try:
            for arm in ('r250', 'r150'):
                src = base_pre.copy()
                if arm == 'r150':
                    src['smiles'] = [r150_xf.get(m, s) for m, s in zip(src.molecule_id, src.smiles)]
                out, tg = [], {}
                for m, s in zip(src.molecule_id, src.smiles):
                    e = ENG.get(m) or {}
                    new, tag, _ = ns0['e2r2_row'](s.split(';'), e.get('smiles') or [], key)
                    tg[tag] = tg.get(tag, 0) + 1
                    out.append((m, ';'.join(new)))
                tags[arm] = tg
                pd.DataFrame(out, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
                rows += [(f'{arm}mi:r2', m, s) for m, s in out]
                ns = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, chem=chem, _Ch2=Chem)
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(post, f'{panel}:{arm}mi:post', 'exec'), ns)
                s2 = pd.read_csv('submission.csv')
                rows += [(f'{arm}mi:post', str(m), str(x)) for m, x in zip(s2.molecule_id, s2.smiles)]
        finally:
            os.chdir(cwd)
        Vm = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
        Vm.to_parquet(os.path.join(od, 'p070_mi_variants.parquet'), index=False)
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in Vm.groupby('variant')}
        ref = dict(zip(*V68[V68.variant == 'rank2:post'][['molecule_id', 'smiles']].astype(str).values.T))
        r150p = dict(zip(*V70[V70.variant == 'r150:post'][['molecule_id', 'smiles']].astype(str).values.T))
        diff250 = [m for m in ref if S['r250mi:post'][m] != ref[m]]
        diff150 = [m for m in ref if S['r150mi:post'][m] != r150p.get(m, ref[m])]
        M = dict(panel=panel, tags=tags, n_mol=len(ref), n_post_diff_r250=len(diff250), n_post_diff_r150=len(diff150),
                 diff_r250=diff250, diff_r150=diff150)
        json.dump(M, open(os.path.join(od, 'p070_mi_meta.json'), 'w'), indent=1)
        print('[p070 mi]', panel, json.dumps({k: v for k, v in M.items() if not k.startswith('diff_')}), flush=True)


# ------------------------------------------------------------------------------------------------ score
def score():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok
    from rdkit import Chem
    from p047_analyze import is_peptide
    from concurrent.futures import ProcessPoolExecutor
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))
    P68 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p068-gate0/per_molecule.parquet'))
    rows = []
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in PANELS:
        w = os.path.join(OUT, panel)
        meta = json.load(open(os.path.join(w, 'p070_meta.json')))
        assert not any(v['n_mismatch'] for v in meta['identity_control'].values())
        V = pd.read_parquet(os.path.join(w, 'p070_variants.parquet'))
        mi_path = os.path.join(w, 'p070_mi_variants.parquet')
        Vm = pd.read_parquet(mi_path) if os.path.exists(mi_path) else None
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet')).set_index('molecule_id')
        tgt = meta['targets']
        uniq = set()
        for v in S:
            for m in tgt:
                uniq.update(x for x in S[v][m].split(';') if x and x != 'CCO')
        uniq.update(x for x in meta['pc0_after_c15'].values() if x)
        uniq.update(x for x in meta['pc0_raw'].values() if x)
        if Vm is not None:
            for v, g in Vm[Vm.variant.str.endswith(':post')].groupby('variant'):
                for s in g.smiles:
                    uniq.update(x for x in s.split(';') if x and x != 'CCO')
        uniq = sorted(uniq)
        with ProcessPoolExecutor(workers) as ex:
            K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=32)))

        def keys_of(s, dedupe):
            toks = [x for x in s.split(';') if x and x != 'CCO']
            toks = dedupe_candidates(toks, 25) if dedupe else toks[:25]
            return [K.get(g) or metric_key(g) for g in toks]

        def rank_of(s, tk, dedupe=True):
            L = keys_of(s, dedupe)
            return L.index(tk) + 1 if tk in L else 26
        rel = pd.read_parquet(os.path.join(ROOT, 'data/processed/p046/replay', panel, 'p046_diag.parquet'))
        rel = dict(zip(rel.molecule_id.astype(str), rel.rel))
        for m in tgt:
            tk = truth.at[m, 'key']
            d = dict(panel=panel, molecule_id=m, truth=tk, rel=float(rel[m]), band='150-250' if rel[m] > 150 else '100-150',
                     pc0_correct=K.get(meta['pc0_after_c15'][m]) == tk if meta['pc0_after_c15'][m] else False,
                     pc0raw_correct=K.get(meta['pc0_raw'][m]) == tk if meta['pc0_raw'][m] else False,
                     pc0_moved_by_c15=K.get(meta['pc0_after_c15'][m]) != K.get(meta['pc0_raw'][m]),
                     pep=bool(is_peptide(Chem.MolFromSmiles(truth.at[m, 'smiles']))) if panel == 'mb116' else None,
                     sib=bool(is_sib.get(m, False)) if panel != 'mb116' else None)
            for arm in ARMS:
                for st in STAGES:
                    d[f'rank_{arm}_{st}'] = rank_of(S[f'{arm}:{st}'][m], tk, dedupe=(st == 'post'))
                L = keys_of(S[f'{arm}:c19'][m], False)
                d[f'top1_is_pc0_{arm}_c19'] = bool(L) and L[0] == K.get(meta['pc0_after_c15'][m])
                Lv = keys_of(S[f'{arm}:v4'][m], False)
                d[f'top1_is_pc0_{arm}_v4'] = bool(Lv) and Lv[0] == K.get(meta['pc0_after_c15'][m])
                d[f'xf_moved_{arm}'] = m in meta[arm]['xf_moved']
                d[f'r2_changed_{arm}'] = m in meta[arm]['r2_changed']
                d[f'gl2_missing_{arm}'] = m in meta[arm]['gl2_missing_mol']
            if Vm is not None:
                Sm = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in Vm.groupby('variant')}
                for arm in ('r250', 'r150'):
                    d[f'rank_{arm}mi_post'] = rank_of(Sm[f'{arm}mi:post'][m], tk)
            rows.append(d)
        print('[p070 score]', panel, len(tgt), 'targets', len(uniq), 'keys', flush=True)
    P = pd.DataFrame(rows)
    rr = lambda r: np.where(np.asarray(r) <= 25, 1.0 / np.asarray(r), 0.0)
    # identity: r250:post の順位 = p068 g0 の rank_rank2 (公式 key)
    pm = P68.set_index(['panel', 'molecule_id']).rank_rank2
    P['rank_p068'] = [pm.get((p, m)) for p, m in zip(P.panel, P.molecule_id)]
    n_rank_mismatch = int((P.rank_p068 != P.rank_r250_post).sum())
    for a in ARMS:
        for st in STAGES:
            P[f'rr_{a}_{st}'] = rr(P[f'rank_{a}_{st}'])
    for a in ('r150', 'r100'):
        for st in STAGES:
            P[f'd_{a}_{st}'] = P[f'rr_{a}_{st}'] - P[f'rr_r250_{st}']
    if 'rank_r250mi_post' in P:
        P['d_r250mi_post'] = rr(P.rank_r250mi_post) - P.rr_r250_post
        P['d_r150mi_post'] = rr(P.rank_r150mi_post) - P.rr_r250_post
    full_n = {'mb116': 116, 'e180_400': 400, 'e180_rest1172': 1172}

    def summ(df, n_full, arm='r150'):
        """df = 対象分子 (この arm で新たに昇格しうる分子)。panel 全体の paired Δ は対象外を 0 で埋める"""
        band = df if arm == 'r100' else df[df.band == '150-250']
        out = dict(n_full=int(n_full), n_new_promoted=int(len(band)))
        for st in STAGES:
            d = band[f'd_{arm}_{st}'].values
            dd = np.concatenate([d, np.zeros(n_full - len(d))])
            m_, (lo, hi) = paired_delta_ci(np.zeros(n_full), dd)
            out[st] = dict(delta=float(m_), ci95=[float(lo), float(hi)], sum_drr=float(d.sum()), n_up=int((d > 0).sum()),
                           n_down=int((d < 0).sum()), sd_d_full=float(dd.std(ddof=1)))
        r1c = band[f'rank_r250_post'] == 1
        out['r1_correct_before'] = int(r1c.sum())
        out['r1_correct_lost'] = int((r1c & (band[f'rank_{arm}_post'] > 1)).sum())
        out['pc0_correct'] = int(band.pc0_correct.sum())
        out['pc0_correct_and_r1_wrong'] = int((band.pc0_correct & ~r1c).sum())
        out['gain_to_top1'] = int(((band[f'rank_{arm}_post'] == 1) & (band.rank_r250_post > 1)).sum())
        out['gain_from_rank_hist'] = {str(k): int(v) for k, v in band[(band[f'rank_{arm}_post'] < band.rank_r250_post)].rank_r250_post.value_counts().sort_index().items()}
        out['loss_from_rank_hist'] = {str(k): int(v) for k, v in band[(band[f'rank_{arm}_post'] > band.rank_r250_post)].rank_r250_post.value_counts().sort_index().items()}
        out['top1_is_pc0_v4'] = int(band[f'top1_is_pc0_{arm}_v4'].sum())
        out['top1_is_pc0_c19'] = int(band[f'top1_is_pc0_{arm}_c19'].sum())
        out['fusion_rejected'] = int((band[f'top1_is_pc0_{arm}_v4'] & ~band[f'top1_is_pc0_{arm}_c19']).sum())
        out['fusion_rejected_pc0_correct'] = int((band[f'top1_is_pc0_{arm}_v4'] & ~band[f'top1_is_pc0_{arm}_c19'] & band.pc0_correct).sum())
        out['pc0_moved_by_c15'] = int(band.pc0_moved_by_c15.sum())
        out['pc0raw_correct'] = int(band.pc0raw_correct.sum())
        out['xf_moved_arm'] = int(band[f'xf_moved_{arm}'].sum())
        out['xf_moved_r250'] = int(band['xf_moved_r250'].sum())
        out['r2_changed_arm'] = int(band[f'r2_changed_{arm}'].sum())
        out['gl2_missing_arm'] = int(band[f'gl2_missing_{arm}'].sum())
        out['xf_or_r2_diff_from_r250'] = int(((band[f'xf_moved_{arm}'] != band.xf_moved_r250) | (band[f'r2_changed_{arm}'] != band.r2_changed_r250)).sum())
        return out
    res = dict(rule='記述 (判定に使わない)。判定は LB 1 本 (submission-p070-rule)', n_rank_mismatch_vs_p068=n_rank_mismatch, panels={}, layers={})
    E = P[P.panel != 'mb116']
    M = P[P.panel == 'mb116']
    pep_all = P68[P68.panel == 'mb116'].pep
    n_mb_nonpep = int((pep_all == False).sum())  # noqa: E712
    n_e_sib = int((P68[P68.panel != 'mb116'].sib == True).sum())  # noqa: E712
    for arm in ('r150', 'r100'):
        res['panels'][arm] = {'mb116': summ(M, 116, arm), 'mb116_nonpep': summ(M[M.pep == False], n_mb_nonpep, arm),  # noqa: E712
                              'e180_all1572': summ(E, 1572, arm), 'e180_400': summ(P[P.panel == 'e180_400'], 400, arm),
                              'e180_rest1172': summ(P[P.panel == 'e180_rest1172'], 1172, arm),
                              'e180_sib': summ(E[E.sib == True], n_e_sib, arm),  # noqa: E712
                              'e180_nosib': summ(E[E.sib == False], 1572 - n_e_sib, arm)}  # noqa: E712
    # D(f): f = test のうち「正解が engine の pool の外」(E180 型) の割合、残りを pool 内 (MB116 型) と置く。post 段の Δ で
    res['D_f'] = {}
    for arm in ('r150', 'r100'):
        dE = res['panels'][arm]['e180_all1572']['post']['delta']
        for mname in ('mb116', 'mb116_nonpep'):
            dM = res['panels'][arm][mname]['post']['delta']
            fstar = (-dM / (dE - dM)) if dE != dM else None
            res['D_f'][f'{arm}_{mname}'] = dict(dE=dE, dM=dM, f_breakeven=fstar,
                                                 D={f'{f:.2f}': float(f * dE + (1 - f) * dM) for f in (0.0, 0.2, 0.28, 0.4, 0.52, 0.6, 0.8, 1.0)})
    if 'd_r150mi_post' in P:
        band = P[P.band == '150-250']
        res['mi'] = dict(r150mi_minus_r150_sum_drr=float((rr(band.rank_r150mi_post) - band.rr_r150_post).sum()),
                         r250mi_minus_r250_sum_drr_targets=float(P.d_r250mi_post.sum()))
    json.dump(res, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    P.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    import shutil
    for p in PANELS:
        shutil.copyfile(os.path.join(OUT, p, 'p070_meta.json'), os.path.join(EV, f'replay_meta_{p}.json'))
        mp = os.path.join(OUT, p, 'p070_mi_meta.json')
        if os.path.exists(mp):
            shutil.copyfile(mp, os.path.join(EV, f'mi_meta_{p}.json'))
    print('rank mismatch vs p068', n_rank_mismatch)
    for arm in ('r150', 'r100'):
        for k, v in res['panels'][arm].items():
            print(arm, k, json.dumps(dict(n=v['n_new_promoted'], v4=round(v['v4']['delta'], 4), post=round(v['post']['delta'], 4),
                                          ci=[round(x, 4) for x in v['post']['ci95']], up=v['post']['n_up'], down=v['post']['n_down'],
                                          r1_lost=v['r1_correct_lost'], gain_top1=v['gain_to_top1'], fus_rej=v['fusion_rejected'],
                                          gl2_miss=v['gl2_missing_arm'])), flush=True)
    print('D(f)', json.dumps(res['D_f']))
    if 'mi' in res:
        print('mi', res['mi'])


_p132_guard(__name__, {'ASSET', 'WK'})   # REL_TH は外から 20 か所書かれる (凍結の側) ので元に残す

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('replay', 'mi', 'score'))
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'replay': lambda: replay(ps), 'mi': lambda: mi(ps), 'score': score}[a.stage]()
