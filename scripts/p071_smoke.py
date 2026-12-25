"""PROP-071 の offline smoke: 提出物そのもの (data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb) のセルの文字列で回す。

検査:
  1. BIO の健全性セル (engine 2 の直後) を、手元の /kaggle/input の写し (tmp に資産 Dataset casmi26-p071-assets のリンク) と
     手元の engine 2 の実走ログ (new BIO、`data/processed/p071/e2/new/mb116/eng_runner.log`) で → [p071] BIO_OK
     故障注入 (どれも assert で止まり submission.csv が消える): (a) 旧の資産 Dataset も置く (bio_fp.npy が 2 本) (b) engine 2 のログが旧 BIO
     (62,744) (c) MANIFEST_p026 の 1 本の sha256 を書き換えた資産
  2. parity (hidden 扱い、gate 0 の部分再生と同じ入力 = new BIO の ENG・足した GL/ICE の点・align_base の BASE): 提出 NB の cell 15 後半・
     cell 17・p070 健全性・GL 健全性 (gl_items は保存物の GL の候補から作る)・fraggap・cell 19・XF・rank2 の 2 セル (key = metric_identity)・
     stereo 除去 を順に exec。cell 17 の出力 = gate 0 の new:r150:v4、XF の後 = new:r150:xf (文字列一致、全分子)。最終 list は
     gate 0 の new:r150:post (rank2 の key = score_key) と metric_identity の list で比べ、違う分子を数える (採点は p071_sub_check.py)
  3. GL の健全性の故障注入: GL の点を分子の 10% で全部 None にする → 線 0.95 を割って assert、submission.csv が消える
  4. 名前の衝突: 新しい 2 セルが書く名前を、後ろのセルが代入より前に読まない (AST)
出力: experiments/evidence/p071-nb/smoke.json・smoke_final.parquet (variant 'p71:post'、sub_check の入力)
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_smoke.py
"""
import contextlib, copy, functools, gc, io, json, os, shutil, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p071-nb')
ASSET_NEW = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p071-assets')
ASSET_OLD = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
LOG_NEW = os.path.join(ROOT, 'data/processed/p071/e2/new/mb116/eng_runner.log')
LOG_OLD = os.path.join(ROOT, 'data/processed/p071/e2/old/mb116/eng_runner.log')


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


def bio_case(cell, wd, dirs, log, is_rerun=True):
    """dirs: {名前: 実体の dir} を tmp の input に置き、BIO の健全性セルを回す。(例外の文 or None, submission.csv が残ったか, ログ)"""
    import numpy as np, pandas as pd
    inp = os.path.join(wd, 'input'); shutil.rmtree(inp, ignore_errors=True); os.makedirs(inp)
    for n, d in dirs.items():
        os.symlink(d, os.path.join(inp, n))
    code = cell.replace('/kaggle/input', inp)
    pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO']}).to_csv(os.path.join(wd, 'submission.csv'), index=False)
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, IS_RERUN=is_rerun,
              rr=types.SimpleNamespace(stdout=open(log).read()))
    cwd = os.getcwd(); os.chdir(wd)
    try:
        try:
            out = exe(ns, code, 'bio'); err = None
        except AssertionError as e:
            out, err = '', str(e)[:300]
        return err, os.path.exists('submission.csv'), out, ns.get('P71')
    finally:
        os.chdir(cwd)


def main():
    import numpy as np, pandas as pd
    import p070_gate0 as G
    import p071_replay as R
    import p071_parts as Q
    from p068_smoke import stored_loaded
    from p070_rel import TAG as TAG70, C11_HEAD
    chem, ice_fuse, gl_fuse = R._mods()
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import rdkit
    assert rdkit.__version__ == '2025.03.6'
    cells = code_cells(NB)
    ibio, igl = [k for k, c in enumerate(cells) if c.startswith(Q.TAG)]
    assert cells[ibio] == Q.BIO_HEALTH and cells[igl] == Q.GL_HEALTH
    i15, i17, ih70 = one(cells, '# --- CLAW FIX'), one(cells, C11_HEAD), one(cells, TAG70)
    ifg, i19, ixf = one(cells, '# [PROP-060 追加: fraggap'), one(cells, '# [PROP-042 置換: cell 19'), one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert igl == i15 + 1 and cells[ir2].count('metric_identity(s)') == 1
    res = dict(nb=NB, bio={}, panels={}, inject={})
    # 4. 名前の衝突
    clash = {}
    for i_new in (ibio, igl):
        mine = stored_loaded(cells[i_new])[0]
        for j in range(i_new + 1, len(cells)):
            if j in (ibio, igl):
                continue
            st, ld = stored_loaded(cells[j])
            hit = sorted((mine & ld) - st)
            if hit:
                clash[f'{i_new}->{j}'] = hit
    res['name_clash_later_cells'] = clash
    root_wd = tempfile.mkdtemp(prefix='p071_smoke_')
    # 1. BIO の健全性
    wd = os.path.join(root_wd, 'bio'); os.makedirs(wd)
    t = time.time()
    err, keep, out, p71 = bio_case(cells[ibio], wd, {'casmi26-p071-assets': ASSET_NEW}, LOG_NEW)
    res['bio']['ok'] = dict(raised=err, submission_csv_exists=keep, bio_ok='[p071] BIO_OK' in out, P71=p71, secs=round(time.time() - t, 1))
    print('[p071 smoke] bio ok', json.dumps(res['bio']['ok'], default=str)[:600], flush=True)
    tamper = os.path.join(root_wd, 'tamper_asset'); os.makedirs(tamper)
    for n in os.listdir(ASSET_NEW):
        if n != 'MANIFEST_p026.json':
            os.symlink(os.path.join(ASSET_NEW, n), os.path.join(tamper, n))
    m26 = json.load(open(os.path.join(ASSET_NEW, 'MANIFEST_p026.json')))
    k0 = sorted(k for k in m26['files'] if k.startswith('casmi26-ranker-features/'))[0]
    m26['files'][k0]['sha256'] = '0' * 64
    json.dump(m26, open(os.path.join(tamper, 'MANIFEST_p026.json'), 'w'))
    for name, dirs, log in (('a_two_bio', {'casmi26-p071-assets': ASSET_NEW, 'casmi26-p026-b420-assets': ASSET_OLD}, LOG_NEW),
                            ('b_old_engine_log', {'casmi26-p071-assets': ASSET_NEW}, LOG_OLD),
                            ('c_asset_sha', {'casmi26-p071-assets': tamper}, LOG_NEW)):
        err, keep, out, p71 = bio_case(cells[ibio], wd, dirs, log)
        res['inject'][f'bio_{name}'] = dict(raised=err is not None, msg=err, submission_csv_exists=keep)
        print('[p071 smoke] inject', name, res['inject'][f'bio_{name}'], flush=True)
    # 2・3. parity と GL の健全性
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    finals = []
    for panel in ('e180_400', 'mb116'):
        od = R.pdir(panel)
        meta = json.load(open(os.path.join(od, 'p071_meta.json')))
        mids = meta['targets'] + meta['controls']
        V = pd.read_parquet(os.path.join(od, 'p071_variants.parquet'))
        g = {v: dict(zip(d.molecule_id, d.smiles)) for v, d in V.groupby('variant')}
        te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
        wdp = os.path.join(root_wd, panel); comp = os.path.join(wdp, 'comp'); os.makedirs(comp)
        pd.DataFrame({'molecule_id': list(te.molecule_id.astype(str).unique()), 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
        wk = os.path.join(ROOT, G.PANELS[panel], G.WK)
        ENG = R.eng('new', panel)
        PC_RAW = json.load(open(os.path.join(wk, 'pc_lists.json')))
        PC = {m: copy.deepcopy(PC_RAW[m]) for m in mids if m in PC_RAW}
        BASE, ICE, GL, _, _ = G.build_base(panel, G.PANELS[panel], mids, workers, chem)
        R.align_base(BASE, PC_RAW, panel, mids, chem)
        for name, D in (('gl', GL), ('ice', ICE)):
            for m, d in R._load_add(od, name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    tg.setdefault(c, v)
        for m in mids:
            p = PC.get(m)
            if p and p.get('pc') and BASE[m][2] < G.LIB_TAU:
                p['pc_form'] = [CalcMolFormula(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else x for x in p['pc']]
        GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json')))

        def fake_run_gl(pkg_dir, items, workdir='', **kw):
            return {it['mid']: {c: (GL2.get(it['mid']) or {}).get(c) for c in it['cands']} for it in items}
        gl_mod = types.SimpleNamespace(**{k: getattr(gl_fuse, k) for k in dir(gl_fuse) if not k.startswith('__')})
        gl_mod.run_gl = fake_run_gl
        gl_items = [dict(mid=m, cands=list(GL[m])) for m in mids if GL.get(m)]
        ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, T0=time.time(), chem=chem,
                  ice_fuse=ice_fuse, gl_fuse=gl_mod, torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)),
                  te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
                  IS_RERUN=True, _sig='mock-hidden', LIB_TAU=G.LIB_TAU, REL_TH=G.REL_TH, TOPN=G.TOPN, ICE_LAM=1.0, GL_LAM=1.0,
                  ICE_PC=True, BASE_ICE=False, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
                  ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE, GL_PKG='-', ICE_PKG='-', _Ch2=Chem, _CMF2=CalcMolFormula,
                  ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0),
                  gl_items=gl_items, P71={'mode': 'hidden'}, _bad71=[])
        cwd = os.getcwd(); os.chdir(wdp)
        t = time.time()
        try:
            exe(ns, cells[i15][cells[i15].index('def gl_of(m):'):], 'c15tail')
            snap_gl = copy.deepcopy(ns['GL_SCORES'])
            log_gl = exe(ns, cells[igl], 'gl_health')
            gl_h = json.load(open('p071_health.json'))
            exe(ns, cells[i17], 'c17')
            v4 = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            log70 = exe(ns, cells[ih70], 'p070_health')
            fg = cells[ifg].replace("'/kaggle/working", "'" + wdp)
            exe(ns, fg, 'fg'); exe(ns, cells[i19], 'c19'); exe(ns, cells[ixf], 'xf')
            xf = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            log68r = exe(ns, cells[ir2], 'r2'); log68 = exe(ns, cells[ir2h], 'r2h'); exe(ns, cells[ipost], 'post')
            fin = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            mi = ns['metric_identity']
            idl = lambda s: [mi(x) for x in str(s).split(';') if x and x != 'CCO']
            post_str_diff = [m for m in mids if fin[m] != g['new:r150:post'][m]]
            post_id_diff = [m for m in mids if idl(fin[m]) != idl(g['new:r150:post'][m])]
            r = dict(n=len(mids), seconds=round(time.time() - t, 1), gl_health=gl_h, p071_gl_ok='[p071] HEALTH_OK' in log_gl,
                     p070_ok='[p070] HEALTH_OK' in log70, p068_ok='[p068] HEALTH_OK' in log68, rank2=ns['P68'],
                     parity_v4_mismatch=sum(v4[m] != g['new:r150:v4'][m] for m in mids),
                     parity_xf_mismatch=sum(xf[m] != g['new:r150:xf'][m] for m in mids),
                     post_vs_scorekey_rank2_string_diff=len(post_str_diff), post_vs_scorekey_rank2_identity_diff=len(post_id_diff),
                     identity_diff_examples=post_id_diff[:5])
            finals += [(f'{panel}', m, fin[m]) for m in mids]
            # 3. GL の健全性の故障注入: 分子の 10% で GL の点を全部 None
            ns['GL_SCORES'] = copy.deepcopy(snap_gl)
            drop = [it['mid'] for it in gl_items][: max(1, len(gl_items) // 10)]
            for m in drop:
                ns['GL_SCORES'][m] = {c: None for c in ns['GL_SCORES'][m]}
            ns['_bad71'] = []
            try:
                exe(ns, cells[igl], 'gl_health_inject'); caught = None
            except AssertionError as ex:
                caught = str(ex)[:200]
            res['inject'][f'gl_coverage_{panel}'] = dict(raised=caught is not None, msg=caught, submission_csv_exists=os.path.exists('submission.csv'),
                                                         dropped=len(drop), of=len(gl_items))
        finally:
            os.chdir(cwd)
        res['panels'][panel] = r
        print('[p071 smoke]', panel, json.dumps(r, default=str)[:900], flush=True)
        print('[p071 smoke] inject gl', res['inject'][f'gl_coverage_{panel}'], flush=True)
        assert r['parity_v4_mismatch'] == 0 and r['parity_xf_mismatch'] == 0 and r['p071_gl_ok'] and r['p070_ok'] and r['p068_ok'], r
    os.makedirs(EV, exist_ok=True)
    pd.DataFrame([dict(variant='p71:post', panel=p, molecule_id=m, smiles=s) for p, m, s in finals]).to_parquet(os.path.join(EV, 'smoke_final.parquet'), index=False)
    b = res['bio']['ok']
    ok = (not clash and b['raised'] is None and b['submission_csv_exists'] and b['bio_ok']
          and all(v['raised'] and not v['submission_csv_exists'] for v in res['inject'].values()))
    res['SMOKE_OK'] = bool(ok)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p071 smoke]', 'SMOKE_OK' if ok else 'SMOKE_FAIL', json.dumps(dict(clash=clash)), flush=True)
    assert ok


if __name__ == '__main__':
    main()
