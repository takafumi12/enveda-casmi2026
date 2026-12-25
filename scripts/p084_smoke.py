"""PROP-084 の offline smoke: 提出物そのもの (data/processed/kaggle_push/casmi26-p084-src/casmi26-p084.ipynb) のセルの文字列で回す。
scripts/p071_smoke.py の写しに、PCL の健全性セルの検査と故障注入を足し、parity の参照を PROP-084 U7 の再生 (+PCL の engine 2) に替えた。

検査:
  1. BIO (p071) と PCL (p084) の健全性セルを、手元の /kaggle/input の写し (casmi26-p071-assets + PCL Dataset のリンク) と
     手元の engine 2 (+PCL) の実走ログ (`data/processed/p084/e2/pcl/mb116/eng_runner.log`) で → [p071] BIO_OK・[p084] PCL_OK
     PCL の故障注入 (どれも assert で止まり submission.csv が消える): (a) engine 2 のログが PCL なし (p071 の engine 2) (b) ログに
     `PubChemLite CC0 skipped` (17 行の try が黙って戻った) (c) PCL の 1 ファイルの sha256 違い (d) PCL Dataset が 2 組 (e) PCL Dataset が無い
     (f) engine 2 のログが空。BIO の故障注入は p071 と同じ 3 種
  2. parity (hidden 扱い、U7 の再生と同じ入力 = +PCL の ENG・足した GL/ICE の点・align_base の BASE): cell 15 後半 → … → stereo 除去。
     cell 17 の出力 = U7 の new:r150:v4、XF の後 = new:r150:xf (文字列一致、全分子)。最終は new:r150:post と metric_identity で比べる
  3. GL の健全性の故障注入 (p071 と同じ)  4. 名前の衝突 (新しいセルも含む)
出力: experiments/evidence/p084-nb/smoke.json・smoke_final.parquet
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p084_smoke.py
"""
import contextlib, copy, functools, gc, io, json, os, shutil, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p084-src/casmi26-p084.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p084-nb')
ASSET_NEW = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p071-assets')
ASSET_OLD = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
LOG_NEW = os.path.join(ROOT, 'data/processed/p084/e2/pcl/mb116/eng_runner.log')
LOG_OLD = os.path.join(ROOT, 'data/processed/p071/e2/old/mb116/eng_runner.log')
LOG_NOPCL = os.path.join(ROOT, 'data/processed/p071/e2/new/mb116/eng_runner.log')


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


def bio_case(cell, wd, dirs, log, is_rerun=True, pre=(), var='P71', log_text=None):
    """dirs: {名前: 実体の dir} を tmp の input に置き、BIO の健全性セルを回す。(例外の文 or None, submission.csv が残ったか, ログ)"""
    import numpy as np, pandas as pd
    inp = os.path.join(wd, 'input'); shutil.rmtree(inp, ignore_errors=True); os.makedirs(inp)
    for n, d in dirs.items():
        os.symlink(d, os.path.join(inp, n))
    code = cell.replace('/kaggle/input', inp)
    pre = [c.replace('/kaggle/input', inp) for c in pre]
    pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO']}).to_csv(os.path.join(wd, 'submission.csv'), index=False)
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, IS_RERUN=is_rerun,
              rr=types.SimpleNamespace(stdout=open(log).read() if log_text is None else log_text))
    cwd = os.getcwd(); os.chdir(wd)
    try:
        try:
            for k, c in enumerate(pre):
                exe(ns, c, f'pre{k}')
            out = exe(ns, code, 'bio'); err = None
        except AssertionError as e:
            out, err = '', str(e)[:300]
        return err, os.path.exists('submission.csv'), out, ns.get(var)
    finally:
        os.chdir(cwd)


def main():
    import numpy as np, pandas as pd
    import p070_gate0 as G
    import p084_replay as R
    import p084_parts as Q84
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
    ipcl = one(cells, Q84.TAG)
    assert cells[ipcl] == Q84.PCL_HEALTH and ipcl == ibio + 1
    i15, i17, ih70 = one(cells, '# --- CLAW FIX'), one(cells, C11_HEAD), one(cells, TAG70)
    ifg, i19, ixf = one(cells, '# [PROP-060 追加: fraggap'), one(cells, '# [PROP-042 置換: cell 19'), one(cells, '# [PROP-062 追加 (採点経路)]')
    ir2, ir2h = one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性')
    ipost = one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    assert igl == i15 + 1 and cells[ir2].count('metric_identity(s)') == 1
    res = dict(nb=NB, bio={}, panels={}, inject={})
    # 4. 名前の衝突
    clash = {}
    for i_new in (ibio, igl, ipcl):
        mine = stored_loaded(cells[i_new])[0]
        for j in range(i_new + 1, len(cells)):
            if j in (ibio, igl, ipcl):
                continue
            st, ld = stored_loaded(cells[j])
            hit = sorted((mine & ld) - st)
            if hit:
                clash[f'{i_new}->{j}'] = hit
    res['name_clash_later_cells'] = clash
    root_wd = tempfile.mkdtemp(prefix='p084_smoke_')
    # 1. BIO の健全性
    wd = os.path.join(root_wd, 'bio'); os.makedirs(wd)
    t = time.time()
    err, keep, out, p71 = bio_case(cells[ibio], wd, {'casmi26-p071-assets': ASSET_NEW}, LOG_NEW)
    res['bio']['ok'] = dict(raised=err, submission_csv_exists=keep, bio_ok='[p071] BIO_OK' in out, P71=p71, secs=round(time.time() - t, 1))
    print('[p084 smoke] bio ok', json.dumps(res['bio']['ok'], default=str)[:600], flush=True)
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
        print('[p084 smoke] inject', name, res['inject'][f'bio_{name}'], flush=True)
    # 1b. PCL の健全性 (BIO の健全性セルを先に回す = NB と同じ順)
    PCLD = Q84.PCL_LOCAL
    base_dirs = {'casmi26-p071-assets': ASSET_NEW, Q84.PCL_DS_NAME: PCLD}
    err, keep, out, p84 = bio_case(cells[ipcl], wd, base_dirs, LOG_NEW, pre=[cells[ibio]], var='P84')
    res['pcl'] = dict(raised=err, submission_csv_exists=keep, pcl_ok='[p084] PCL_OK' in out, P84=p84)
    print('[p084 smoke] pcl ok', json.dumps(res['pcl'], default=str)[:800], flush=True)
    tp = os.path.join(root_wd, 'tamper_pcl'); os.makedirs(tp)
    for n in ('pubchemlite_fp.npy', 'pubchemlite_meta.pkl', 'MANIFEST.json'):
        os.symlink(os.path.join(PCLD, n), os.path.join(tp, n))
    m = np.load(os.path.join(PCLD, 'pubchemlite_mass.npy')); m[0] += 1e-3; np.save(os.path.join(tp, 'pubchemlite_mass.npy'), m)
    tp2 = os.path.join(root_wd, 'pcl_copy2'); os.makedirs(tp2)
    for n in os.listdir(PCLD):
        os.symlink(os.path.join(PCLD, n), os.path.join(tp2, n))
    logtxt = open(LOG_NEW).read()
    import re as _re
    skipped = _re.sub(r'\+ PubChemLite CC0 [0-9,]+ new structures', "PubChemLite CC0 skipped: MemoryError()", logtxt)
    assert skipped != logtxt
    for name, dirs, log, lt in (('a_engine_log_without_pcl', base_dirs, LOG_NOPCL, None),
                                ('b_log_skipped', base_dirs, LOG_NEW, skipped),
                                ('c_pcl_sha', {'casmi26-p071-assets': ASSET_NEW, Q84.PCL_DS_NAME: tp}, LOG_NEW, None),
                                ('d_two_pcl', dict(base_dirs, pcl_copy2=tp2), LOG_NEW, None),
                                ('e_no_pcl', {'casmi26-p071-assets': ASSET_NEW}, LOG_NEW, None),
                                ('f_empty_log', base_dirs, LOG_NEW, '')):
        # BIO の健全性は正しいログで先に通し、PCL のセルだけに故障を入れる
        err, keep, out, _ = bio_case(cells[ipcl], wd, dirs, log, pre=[cells[ibio].replace("(rr.stdout or '') if 'rr' in globals() else ''", repr(logtxt))], var='P84', log_text=lt)
        res['inject'][f'pcl_{name}'] = dict(raised=err is not None, msg=err, submission_csv_exists=keep)
        print('[p084 smoke] inject', name, res['inject'][f'pcl_{name}'], flush=True)
    # 2・3. parity と GL の健全性
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    finals = []
    for panel in ('e180_400', 'mb116'):
        od = R.pdir(panel)
        meta = json.load(open(os.path.join(od, 'p084_meta.json')))
        mids = meta['targets'] + meta['controls']
        V = pd.read_parquet(os.path.join(od, 'p084_variants.parquet'))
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
            for m, d in list(R._load_add(R.P71[panel], name).items()) + list(R._load_add(od, name).items()):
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
        print('[p084 smoke]', panel, json.dumps(r, default=str)[:900], flush=True)
        print('[p084 smoke] inject gl', res['inject'][f'gl_coverage_{panel}'], flush=True)
        assert r['parity_v4_mismatch'] == 0 and r['parity_xf_mismatch'] == 0 and r['p071_gl_ok'] and r['p070_ok'] and r['p068_ok'], r
    os.makedirs(EV, exist_ok=True)
    pd.DataFrame([dict(variant='p84:post', panel=p, molecule_id=m, smiles=s) for p, m, s in finals]).to_parquet(os.path.join(EV, 'smoke_final.parquet'), index=False)
    b = res['bio']['ok']
    pc = res['pcl']
    ok = (not clash and b['raised'] is None and b['submission_csv_exists'] and b['bio_ok'] and pc['raised'] is None and pc['submission_csv_exists'] and pc['pcl_ok']
          and all(v['raised'] and not v['submission_csv_exists'] for v in res['inject'].values()))
    res['SMOKE_OK'] = bool(ok)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p084 smoke]', 'SMOKE_OK' if ok else 'SMOKE_FAIL', json.dumps(dict(clash=clash)), flush=True)
    assert ok


if __name__ == '__main__':
    main()
