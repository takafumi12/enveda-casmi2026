"""PROP-079 (info、再生の束): 攻めの本線 casmi26-p071-src の全段の再生 (PROP-076 の仕組み) に腕を足して回す。規則 experiments/evidence/p079-prereg/rules.json。

stage replay (CPU, .venv_fwd = 主 rdkit 2025.3.6): 入力 (BASE・ICE/GL・PubChem・engine 2・2 回目の GL) は p076_funnel.replay_panel と同じ作り方で
  1 回だけ作り、腕ごとに BASE・PC を deepcopy して提出 NB のセルを cell 15 後半 → cell 17 → fraggap → cell 19 → XF → rank2 + 健全性 → stereo 除去の順に exec。
  腕: none (GL_LAM 1.0 = 本線、identity control) / nofwd (cell 19 で forward の点が無い分子の融合・fraggap を飛ばす = A2、
       さらに rank2 も飛ばして最終 = v4 にした A1 を同じ run の中で作る) / lam0.5・lam0.7・lam1.3 (cell 15・19 の GL_LAM)。
  セルへの足し方は 2 か所: (1) cell 19 の metric_identity の lru_cache を腕をまたぐ dict の memo に (値は同じ。MB116 の tautomer を腕ごとに作り直さない)
  (2) nofwd の腕だけ cell 19 の `if e and e['smiles']:` に「forward の点が無い分子でない」を足す。
  identity control (最初に assert): none の v4 / c19 / xf / post が p076 の保存物と全分子で文字列一致。nofwd の v4 も none と一致、λ の腕は v4 が動きうる。
出力: data/processed/p079/replay/<panel>/{p079_variants.parquet,p079_meta.json}
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p079_replay.py --panel e180_400
  (3 panel は scripts/p079_replay_chain.sh を notify_run で)
"""
import argparse, contextlib, copy, gc, io, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import p076_funnel as F

OUT = os.path.join(ROOT, 'data/processed/p079/replay')
ARMS = [('none', 1.0, False), ('nofwd', 1.0, True), ('lam0.5', 0.5, False), ('lam0.7', 0.7, False), ('lam1.3', 1.3, False)]
MI_OLD = ("@lru_cache(maxsize=150000)\ndef metric_identity(smiles):\n    key = canonicalize_smiles_to_ik14(smiles)\n"
          "    return (key, heavy_atom_composition(smiles)) if key else None\n")
MI_NEW = ("def metric_identity(smiles):   # [p079 再生] 腕をまたぐ memo (値は lru_cache 版と同じ)\n    if smiles in _MI79:\n        return _MI79[smiles]\n"
          "    key = canonicalize_smiles_to_ik14(smiles)\n    r = (key, heavy_atom_composition(smiles)) if key else None\n    _MI79[smiles] = r\n    return r\n")
NOFWD_OLD = "        if e and e['smiles']:\n"
NOFWD_NEW = "        if e and e['smiles'] and str(mid) not in _NOFWD79:   # [p079 腕 nofwd] forward の点が無い分子は融合を通さない\n"


def build_inputs(panel, workers):
    """p076_funnel.replay_panel と同じ入力 (腕に依らない部分)"""
    import numpy as np, pandas as pd
    import p070_gate0 as G
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    chem, ice_fuse, gl_fuse = R._mods()
    work = G.PANELS[panel]
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    mids = list(dict.fromkeys(te.molecule_id))
    wk = os.path.join(ROOT, work, G.WK)
    ENG = R.eng('new', panel)
    assert set(mids) <= set(ENG), f'{panel}: 新 BIO の engine 2 の list に無い分子 {len(set(mids) - set(ENG))}'
    PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
    PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
    BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
    n_align = R.align_base(BASE, PC_RAW, panel, mids, chem)
    od71 = R.pdir(panel)
    n_add = {}
    for name, D in (('gl', GL), ('ice', ICE)):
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
    return dict(te=te, mids=mids, ENG=ENG, PC=PC, BASE=BASE, ICE=ICE, GL=GL, GL2=GL2, chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
                meta=dict(smiles_source=src_n, unresolved=unresolved, n_base_aligned=n_align, n_added_scores=n_add))


def nofwd_set(I):
    """forward の点が無い分子 = gl_of(m) が空 かつ ICE に None でない点が無い (cell 19 の fraggap の分岐と同じ判定)"""
    out = set()
    for m in I['mids']:
        g = I['GL'].get(m, {}) if isinstance(I['GL'], dict) else {}
        has_gl = isinstance(g, dict) and any(v is not None for v in g.values())
        ice = I['ICE'].get(m, {}) or {}
        if not has_gl and not any(v is not None for v in ice.values()):
            out.add(m)
    return out


def run_arm(panel, I, cells, arm, lam, skip, NOFWD, MI, od):
    import numpy as np, pandas as pd
    import p070_gate0 as G
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    t0 = time.time()
    gl2_log = []
    GL2 = I['GL2']

    def fake_run_gl(pkg_dir, items, workdir='', **kw):      # 2 回目の GL = G0-1b の保存物。無い候補は None (XF は動かさない側)
        out = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            gl2_log.append(dict(molecule_id=m, n_missing=sum(c not in sv for c in cs)))
            out[m] = {c: sv.get(c) for c in cs}
        return out
    gl_mod = types.SimpleNamespace(**{k: getattr(I['gl_fuse'], k) for k in dir(I['gl_fuse']) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=I['chem'],
              ice_fuse=I['ice_fuse'], gl_fuse=gl_mod, torch=torch_stub, te=I['te'].copy(), COMP=os.path.join(od, 'comp'), MAN={'families': None},
              dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay', IS_RERUN=True, _sig='p079-replay',
              LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=float(lam), ICE_PC=True, BASE_ICE=False,
              SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ICE_SCORES=I['ICE'], GL_SCORES=I['GL'], ENG=I['ENG'], PC=copy.deepcopy(I['PC']), BASE=copy.deepcopy(I['BASE']),
              GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0),
              _MI79=MI, _NOFWD79=(NOFWD if skip else set()))
    i15 = F.one(cells, '# --- CLAW FIX')
    i17 = F.one(cells, '# [PROP-033 置換 A+p4')
    ifg = F.one(cells, '# [PROP-060 追加: fraggap')
    i19 = F.one(cells, '# [PROP-042 置換: cell 19')
    ixf = F.one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = F.one(cells, '# [PROP-068 追加 (採点経路)]'), F.one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = F.one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert cells[i17].count('(rel > 150.0)') == 1 and cells[ir2].count('metric_identity(s)') == 1
    c15 = cells[i15][cells[i15].index('def gl_of(m):'):]
    assert c15.count('GL_LAM') == 2 and cells[i19].count('GL_LAM') == 1, 'GL_LAM の使い場所が想定 (cell 15 に 2・cell 19 に 1) と違う'
    assert cells[i19].count(MI_OLD) == 1
    c19 = cells[i19].replace(MI_OLD, MI_NEW)
    if skip:
        assert c19.count(NOFWD_OLD) == 1
        c19 = c19.replace(NOFWD_OLD, NOFWD_NEW)
    fgc = cells[ifg]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    seq = [('v4', cells[i17]), ('fg', fgc), ('c19', c19), ('xf', cells[ixf]), ('r2', cells[ir2]), ('r2h', cells[ir2h]), ('post', cells[ipost])]
    rows = []
    cwd = os.getcwd(); os.chdir(od)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            exec(compile(c15, f'{panel}:{arm}:c15', 'exec'), ns)
            rows += [('pc_c15', m, ';'.join((ns['PC'].get(m) or {}).get('pc') or [])) for m in I['mids']]
            for st, code in seq:
                exec(compile(code, f'{panel}:{arm}:{st}', 'exec'), ns)
                if st in ('v4', 'c19', 'xf', 'post'):
                    s = pd.read_csv('submission.csv')
                    rows += [(st, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                    if st == 'v4':
                        V4 = dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))
                elif st == 'r2':
                    s = pd.read_csv('submission_p68.csv')
                    rows += [('r2', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                    R2 = dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))
            if skip:      # A1: forward の点が無い分子は rank2 も飛ばす (最終 = v4 の順、stereo 除去は通す)
                pd.DataFrame({'molecule_id': list(R2), 'smiles': [V4[m] if m in NOFWD else R2[m] for m in R2]}).to_csv('submission.csv', index=False)
                exec(compile(cells[ipost], f'{panel}:{arm}:postA1', 'exec'), ns)
                s = pd.read_csv('submission.csv')
                rows += [('postA1', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
    finally:
        os.chdir(cwd)
    L = log.getvalue()
    open(os.path.join(od, f'exec_{arm}.log'), 'w').write(L)
    assert L.count('fused ICE rerank failed') == 0 and 'FRAG FAILED' not in L and 'gl rerank failed' not in L, f'{panel}:{arm}: except'
    assert '[p068] HEALTH_OK' in L, f'{panel}:{arm}: rank2 の健全性が通らない'
    meta = dict(arm=arm, gl_lam=lam, skip_nofwd=skip, merge=dict(ns['stats']), xf=dict(ns['P62']), r2=dict(ns['P68']),
                gl_stats=dict(ns['gl_stats']), ice_stats=dict(ns['ice_stats']),
                n_c19_fail=int(ns['N_C19_FAIL']), n_fg_reordered=int(ns['N_FG_REORDERED']),
                gl2_missing_mol=sorted({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)), secs=round(time.time() - t0, 1))
    return [(arm,) + r for r in rows], meta


def replay_panel(panel, cells, workers, arms):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    t0 = time.time()
    od = os.path.join(OUT, panel)
    assert not os.path.exists(os.path.join(od, 'p079_variants.parquet')), f'{od} に出力が既にある'
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    I = build_inputs(panel, workers)
    mids = I['mids']
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    NOFWD = nofwd_set(I)
    print(f'[p079 replay] {panel} inputs {time.time() - t0:.0f}s n_mol {len(mids)} nofwd {len(NOFWD)}', flush=True)
    # PROP-076 の保存物 (本線の系譜と全段・全分子一致) = identity の参照
    V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
    S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
    MI = {}
    allrows, metas, S = [], {}, {}
    for arm, lam, skip in [a for a in ARMS if a[0] in arms]:
        rows, meta = run_arm(panel, I, cells, arm, lam, skip, NOFWD, MI, od)
        allrows += rows
        S[arm] = {}
        for a, st, m, x in rows:
            S[arm].setdefault(st, {})[m] = x
        ic = {}
        for st in ('v4', 'c19', 'xf', 'post'):
            bad = [m for m in mids if S[arm][st][m] != S76[st][m]]
            ic[st] = dict(n_diff_vs_p076=len(bad), examples=bad[:5])
        meta['vs_p076'] = ic
        metas[arm] = meta
        print(f'[p079 replay] {panel} {arm} done {meta["secs"]}s vs_p076 {json.dumps(ic)} merge {meta["merge"]} xf {meta["xf"].get("n_moved")} '
              f'r2 {meta["r2"].get("n_changed")} gl2_missing {meta["gl2_missing_cand"]}', flush=True)
        if arm == 'none':
            assert not any(v['n_diff_vs_p076'] for v in ic.values()), f'identity control: {ic}'
        if arm == 'nofwd':
            assert ic['v4']['n_diff_vs_p076'] == 0, 'nofwd の v4 が本線と違う'
            ch = {m for m in mids if S[arm]['c19'][m] != S76['c19'][m]}
            assert ch <= NOFWD, f'nofwd 以外の分子の cell 19 が動いた {sorted(ch - NOFWD)[:5]}'
            assert all(S[arm]['c19'][m] == S76['v4'][m] for m in NOFWD if (I['ENG'].get(m) or {}).get('smiles')), 'nofwd の cell 19 が v4 と違う'
    V = pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles'])
    V.to_parquet(os.path.join(od, 'p079_variants.parquet'), index=False)
    json.dump(dict(panel=panel, n_mol=len(mids), nofwd=sorted(NOFWD), inputs=I['meta'], arms=metas, secs=round(time.time() - t0, 1)),
              open(os.path.join(od, 'p079_meta.json'), 'w'), indent=1, default=str)
    print(f'[p079 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append')
    ap.add_argument('--arms', default=','.join(a[0] for a in ARMS))
    a = ap.parse_args()
    cells = F.code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for p in a.panel or list(F.PANELS):
        replay_panel(p, cells, workers, a.arms.split(','))
