"""PROP-070 の offline smoke: 提出物そのもの (data/processed/kaggle_push/casmi26-p070-src/casmi26-p070.ipynb) のセルの文字列で回す。

検査:
  1. parity (hidden 扱い、gate 0 と同じ部分再生の入力): 提出 NB の code 9 後半 (cell 15)・code 11 (cell 17)・健全性・code 13 (fraggap)・
     code 14 (cell 19)・code 18 (XF、2 回目の GL は保存物)・rank2 の 2 セル (R2・p068 HEALTH)・stereo 除去 を順に exec し、
     cell 17 の出力 = gate 0 の r150:v4、最終 = r150:post (MB116・E180 400 の対象 + 対照の全分子で文字列一致)。[p070] HEALTH_OK・[p068] HEALTH_OK
  2. commit 扱い: 入力履歴 In に提出 NB の code 11 を置いて健全性セル → HEALTH_OK (合成の陽性対照)
  3. 故障注入 (どれも assert で止まり submission.csv が残らない):
     (a) hidden で旧 code 11 (rel > 250) の出力に健全性 (b) commit で In に旧 code 11 (c) commit で In が空
  4. 名前の衝突: 健全性セルが書く名前を、後ろのセルが代入より前に読まない (AST)
出力: experiments/evidence/p070-nb/smoke.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p070_smoke.py
"""
import contextlib, copy, functools, gc, io, json, os, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p070-src/casmi26-p070.ipynb')
NB68 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p068-src/casmi26-p068.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p070-nb')
VIS = '654e030e4173780e945252b4a5adf70b'


def code_cells(path):
    nb = json.load(open(path))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def main():
    import numpy as np, pandas as pd
    import p070_gate0 as G
    from p068_smoke import stored_loaded
    from p070_rel import TAG, C11_HEAD
    sys.path.insert(0, os.path.join(G.ASSET, 'casmi26-v3-models/code'))
    sys.path.append(os.path.join(G.ASSET, 'casmi26-iceberg'))
    sys.path.append(os.path.join(G.ASSET, 'casmi26-glacier'))
    from casmi import chem
    import fuse as ice_fuse, gl_fuse
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import rdkit
    assert rdkit.__version__ == '2025.03.6'
    chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
    cells, c68 = code_cells(NB), code_cells(NB68)
    i15, i17, ih = one(cells, '# --- CLAW FIX'), one(cells, C11_HEAD), one(cells, TAG)
    ifg, i19, ixf = one(cells, '# [PROP-060 追加: fraggap'), one(cells, '# [PROP-042 置換: cell 19'), one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert ih == i17 + 2
    health, c17_new, c17_old = cells[ih], cells[i17], c68[one(c68, C11_HEAD)]
    res = dict(nb=NB, panels={}, inject={}, commit={})
    # 4. 名前の衝突
    mine = stored_loaded(health)[0]
    clash = {}
    for j in range(ih + 1, len(cells)):
        st, ld = stored_loaded(cells[j])
        hit = sorted((mine & ld) - st)
        if hit:
            clash[j] = hit
    res['name_clash_later_cells'] = clash
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    root_wd = tempfile.mkdtemp(prefix='p070_smoke_')

    def ns_for(panel):
        """gate 0 の部分再生と同じ入力 (対象 + 対照、BASE・PC は p046 の作り方、ENG は p059)"""
        meta = json.load(open(os.path.join(G.OUT, panel, 'p070_meta.json')))
        mids = meta['targets'] + meta['controls']
        te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
        wd = os.path.join(root_wd, panel); comp = os.path.join(wd, 'comp'); os.makedirs(comp, exist_ok=True)
        pd.DataFrame({'molecule_id': list(te.molecule_id.astype(str).unique()), 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
        wk = os.path.join(ROOT, G.PANELS[panel], G.WK)
        ENG = json.load(open(os.path.join(ROOT, 'data/processed/p059/local', panel, G.WK, 'eng_lists.json')))
        PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
        PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
        BASE, ICE, GL, _, _ = G.build_base(panel, G.PANELS[panel], mids, workers, chem)
        for m in mids:
            p = PC.get(m)
            if p and p.get('pc') and BASE[m][2] < G.LIB_TAU:
                p['pc_form'] = [CalcMolFormula(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else x for x in p['pc']]
        GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json')))

        def fake_run_gl(pkg_dir, items, workdir='', **kw):
            return {it['mid']: {c: (GL2.get(it['mid']) or {}).get(c) for c in it['cands']} for it in items}
        gl_mod = types.SimpleNamespace(**{k: getattr(gl_fuse, k) for k in dir(gl_fuse) if not k.startswith('__')})
        gl_mod.run_gl = fake_run_gl
        ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
                  ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)),
                  te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
                  IS_RERUN=True, _sig='mock-hidden', LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0,
                  ICE_PC=True, BASE_ICE=False, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
                  ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE, GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
                  ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
        return ns, wd, mids

    def exe(ns, code, tag):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, tag, 'exec'), ns)
        return buf.getvalue()

    for panel in ('e180_400', 'mb116'):
        V = pd.read_parquet(os.path.join(G.OUT, panel, 'p070_variants.parquet'))
        g = {v: dict(zip(d.molecule_id, d.smiles)) for v, d in V.groupby('variant')}
        ns, wd, mids = ns_for(panel)
        cwd = os.getcwd(); os.chdir(wd)
        t = time.time()
        try:
            exe(ns, cells[i15][cells[i15].index('def gl_of(m):'):], 'c15tail')
            snap = {k: copy.deepcopy(ns[k]) for k in ('BASE', 'PC', 'ENG', 'ICE_SCORES', 'GL_SCORES')}
            exe(ns, c17_new, 'c17')
            v4 = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            log_h = exe(ns, health, 'p070_health')
            h = json.load(open('p070_health.json'))
            fg = cells[ifg].replace("'/kaggle/working", "'" + wd)
            exe(ns, fg, 'fg'); exe(ns, cells[i19], 'c19'); exe(ns, cells[ixf], 'xf')
            exe(ns, cells[ir2], 'r2'); log68 = exe(ns, cells[ir2h], 'r2h'); exe(ns, cells[ipost], 'post')
            fin = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            r = dict(n=len(mids), seconds=round(time.time() - t, 1), p070_health=h, p070_ok='[p070] HEALTH_OK' in log_h,
                     p068_ok='[p068] HEALTH_OK' in log68,
                     parity_v4_mismatch=sum(v4[m] != g['r150:v4'][m] for m in mids),
                     parity_post_mismatch=sum(fin[m] != g['r150:post'][m] for m in mids))
            # 3a. hidden で旧 code 11 → 健全性が落ち submission.csv が消える
            for k, v in snap.items():
                ns[k] = copy.deepcopy(v)
            exe(ns, c17_old, 'c17_old')
            try:
                exe(ns, health, 'p070_health_inject')
                caught = None
            except AssertionError as ex:
                caught = str(ex)[:200]
            res['inject'][f'a_hidden_old_rule_{panel}'] = dict(raised=caught is not None, msg=caught, submission_csv_exists=os.path.exists('submission.csv'))
        finally:
            os.chdir(cwd)
        res['panels'][panel] = r
        print('[p070 smoke]', panel, json.dumps({k: v for k, v in r.items() if k != 'p070_health'}), json.dumps(h, default=str)[:400], flush=True)
        print('[p070 smoke] inject', res['inject'][f'a_hidden_old_rule_{panel}'], flush=True)
        assert r['parity_v4_mismatch'] == 0 and r['parity_post_mismatch'] == 0 and r['p070_ok'] and r['p068_ok'], r
        assert h['band_150_250'] > 0 and h['band_top1_is_pc0'] == h['band_150_250'], h

    # 2・3b・3c: commit 扱い (合成の陽性対照)
    wd = os.path.join(root_wd, 'commit'); os.makedirs(wd, exist_ok=True)
    cwd = os.getcwd(); os.chdir(wd)
    try:
        for name, hist, expect_ok in (('commit_ok', ['x = 1', c17_new], True), ('b_commit_old_rule', [c17_old], False), ('c_commit_no_In', [], False)):
            pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO']}).to_csv('submission.csv', index=False)
            ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, IS_RERUN=False, In=hist,
                      LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20])
            try:
                out = exe(ns, health, name)
                caught = None
            except AssertionError as ex:
                caught = str(ex)[:200]; out = ''
            d = dict(raised=caught is not None, msg=caught, submission_csv_exists=os.path.exists('submission.csv'),
                     health=json.load(open('p070_health.json')) if os.path.exists('p070_health.json') else None)
            (res['commit'] if expect_ok else res['inject'])[name] = d
            print('[p070 smoke]', name, json.dumps(d, ensure_ascii=False, default=str)[:400], flush=True)
            if os.path.exists('p070_health.json'):
                os.remove('p070_health.json')
    finally:
        os.chdir(cwd)
    ok = (not clash and not res['commit']['commit_ok']['raised'] and res['commit']['commit_ok']['submission_csv_exists']
          and all(v['raised'] and not v['submission_csv_exists'] for v in res['inject'].values()))
    res['SMOKE_OK'] = bool(ok)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p070 smoke]', 'SMOKE_OK' if ok else 'SMOKE_FAIL', json.dumps(dict(clash=clash)), flush=True)
    assert ok


if __name__ == '__main__':
    main()
