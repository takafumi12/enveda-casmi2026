"""PROP-074 の offline smoke: 提出物そのもの (data/processed/kaggle_push/casmi26-p074-src/casmi26-p074.ipynb) のセルの文字列で確かめる。

検査:
  1. engine 2 の文字列: 提出 NB の ENG_FILES・eng_runner = 手元で回した d7 (scripts/p074_e2.py --cfg d7、時間の log 行を除く) と同じ。
     p071 との差は max_depth の 2 か所だけ
  2. engine 2 の list: d7 (提出版、seed の行なし) = gate 0 の bag (seed の行あり) が MB116・E180 400 の全分子で一致 (死んだ seed の行の確認)
  3. 健全性セル ([p074] HEALTH_OK) を手元の写しで: commit (可視 12 分子、d7 の list と実走ログ) と hidden (MB116 の d7) で OK。
     故障注入 (どれも assert で止まり submission.csv が消える): (a) 書き出した file が depth 6 (p071 のまま) (b) ログの GBM が 12 本
     (c) ENG が本線 p071 の Kaggle の commit の list (古い file が読まれた / depth が効かない) (d) eng_runner に GBM の上書きを足す
  4. 名前の衝突: 新しいセルが書く名前を、後ろのセルが代入より前に読まない (AST)
  5. 後段の parity: 提出 NB のセルで E180 400 を cell 15 後半 → stereo 除去まで回し (scripts/p074_replay.py、P074_NB・P074_ARMS=base,d7)、
     base = p071 の系譜 (identity)、d7:post = gate 0 の bag:post (全分子の文字列一致) → smoke_final.parquet (p074_sub_check.py の入力)
出力: experiments/evidence/p074-nb/smoke.json・smoke_final.parquet
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p074_smoke.py
"""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p074-src/casmi26-p074.ipynb')
NB71 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p074-nb')
E2 = os.path.join(ROOT, 'data/processed/p074/e2')
SMOKE_OUT = os.path.join(ROOT, 'data/processed/p074/smoke')


def code_cells(path):
    nb = json.load(open(path))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def health_case(cell, wd, files, stdout, eng, is_rerun, te_mids):
    """files: {name: source} を wd/eng に書き、健全性セルを回す。(例外の文 or None, submission.csv が残ったか, ログ, P74)"""
    import numpy as np, pandas as pd
    ed = os.path.join(wd, 'eng'); shutil.rmtree(ed, ignore_errors=True); os.makedirs(ed)
    for n, s in files.items():
        open(os.path.join(ed, n), 'w').write(s)
    pd.DataFrame({'molecule_id': ['m1'], 'smiles': ['CCO']}).to_csv(os.path.join(wd, 'submission.csv'), index=False)
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, time=time, IS_RERUN=is_rerun, ENG_DIR=ed,
              ENG_FILES={k: v for k, v in files.items() if k != 'eng_runner.py'}, rr=types.SimpleNamespace(stdout=stdout), ENG=eng,
              _te=pd.DataFrame({'molecule_id': te_mids}))
    cwd = os.getcwd(); os.chdir(wd)
    try:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(cell, 'p074_health', 'exec'), ns)
            err = None
        except AssertionError as e:
            err = str(e)[:300]
        return err, os.path.exists('submission.csv'), buf.getvalue(), ns.get('P74')
    finally:
        os.chdir(cwd)


def main():
    import p074_parts as Q
    import p074_make_nb as M
    import p074_e2 as P
    from p068_smoke import stored_loaded
    res = dict(nb=NB, inject={})
    cells, cells71 = code_cells(NB), code_cells(NB71)
    ie, ih = one(cells, Q.ENG_HEAD), one(cells, Q.TAG)
    EF, _ = M.eng_files(cells[ie]); EF71, _ = M.eng_files(cells71[one(cells71, Q.ENG_HEAD)])
    runner = M.runner_src(cells[ie])
    # 1. engine 2 の文字列
    loc = P.patched('d7')
    for a_, b_ in P.TIMING:
        loc['casmi_engine.py'] = loc['casmi_engine.py'].replace(b_, a_)
    res['strings'] = dict(eq_local_d7={k: EF[k] == loc[k] for k in EF}, runner_sha_ok=Q.sha(runner) == Q.RUNNER_SHA,
                          diff_vs_p071={k: EF[k] != EF71[k] for k in EF},
                          depth_only=all(EF[k].replace(Q.DEPTH_NEW, Q.DEPTH_OLD) == EF71[k] for k in EF))
    assert all(res['strings']['eq_local_d7'].values()) and res['strings']['runner_sha_ok'] and res['strings']['depth_only'], res['strings']
    # 他のセルは p071 と同じ (engine 2 のセルと新しいセルを除く)
    rest = [c for k, c in enumerate(cells) if k not in (ie, ih)]
    rest71 = [c for k, c in enumerate(cells71) if k != one(cells71, Q.ENG_HEAD)]
    res['other_cells_identical'] = rest == rest71
    assert res['other_cells_identical']
    # 2. engine 2 の list: d7 = bag
    res['e2_lists'] = {}
    for p in ('mb116', 'e180_400'):
        a = json.load(open(os.path.join(E2, 'd7', p, 'eng_lists.json'))); b = json.load(open(os.path.join(E2, 'bag', p, 'eng_lists.json')))
        res['e2_lists'][p] = dict(n=len(a), equal=sum(a[m] == b.get(m) for m in a))
        assert sorted(a) == sorted(b) and res['e2_lists'][p]['equal'] == len(a), res['e2_lists']
    # 3. 健全性セル
    files = dict(EF, **{'eng_runner.py': runner})
    files71 = dict(EF71, **{'eng_runner.py': runner})
    log7 = open(os.path.join(E2, 'd7/visible12/eng_runner.log')).read()
    eng7 = json.load(open(os.path.join(E2, 'd7/visible12/eng_lists.json')))
    eng6 = json.load(open(os.path.join(ROOT, 'data/processed/p074/k071out/eng_lists.json')))   # 本線 p071-src v2 の Kaggle の commit の list (古い file が読まれた想定)
    engm = json.load(open(os.path.join(E2, 'd7/mb116/eng_lists.json')))
    logm = open(os.path.join(E2, 'd7/mb116/eng_runner.log')).read()
    wd = tempfile.mkdtemp(prefix='p074_smoke_')
    cell = cells[ih]
    err, keep, out, p74 = health_case(cell, wd, files, log7, eng7, False, sorted(eng7))
    res['health_commit'] = dict(raised=err, submission_csv_exists=keep, ok='[p074] HEALTH_OK' in out, P74=p74)
    err, keep, out, p74 = health_case(cell, wd, files, logm, engm, True, sorted(engm))
    res['health_hidden'] = dict(raised=err, submission_csv_exists=keep, ok='[p074] HEALTH_OK' in out, P74=p74)
    print('[p074 smoke] health', json.dumps({k: res[k] for k in ('health_commit', 'health_hidden')}, default=str)[:1500], flush=True)
    bad_runner = runner + "\nE.RANK.GBM = dict(E.RANK.GBM, max_depth=6)\n"
    for name, f, lg, en in (('a_depth6_files', files71, log7, eng7),
                            ('b_gbm12_log', files, log7.replace('our ranker: 4 GBMs', 'our ranker: 12 GBMs'), eng7),
                            ('c_stale_d6_lists', files, log7, eng6),
                            ('d_runner_overrides_gbm', dict(files, **{'eng_runner.py': bad_runner}), log7, eng7)):
        err, keep, out, _ = health_case(cell, wd, f, lg, en, False, sorted(eng7))
        res['inject'][name] = dict(raised=err is not None, msg=err, submission_csv_exists=keep)
        print('[p074 smoke] inject', name, res['inject'][name], flush=True)
    # 4. 名前の衝突
    mine = stored_loaded(cell)[0]
    clash = {}
    for j in range(ih + 1, len(cells)):
        st, ld = stored_loaded(cells[j])
        hit = sorted((mine & ld) - st)
        if hit:
            clash[str(j)] = hit
    res['name_clash_later_cells'] = clash
    # 5. 後段の parity (E180 400、提出 NB のセル)
    od = os.path.join(SMOKE_OUT, 'e180_400')
    g0 = os.path.join(ROOT, 'data/processed/p074/g0/e180_400')
    if os.path.exists(od):
        shutil.rmtree(od)
    os.makedirs(od)
    for n in ('cands_meta.json', 'missing.json', 'gl_add', 'ice_add'):
        if os.path.exists(os.path.join(g0, n)):
            os.symlink(os.path.join(g0, n), os.path.join(od, n))
    env = dict(os.environ, P074_OUT=SMOKE_OUT, P074_NB=NB, P074_ARMS='base,d7')
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, 'p074_replay.py'), '--stage', 'replay', '--panel', 'e180_400'],
                       env=env, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    assert r.returncode == 0, 'replay failed'
    import pandas as pd
    V = pd.read_parquet(os.path.join(od, 'p074_variants.parquet'))
    G = pd.read_parquet(os.path.join(g0, 'p074_variants.parquet'))
    sv = dict(zip(*V[V.variant == 'd7:post'][['molecule_id', 'smiles']].astype(str).values.T))
    gv = dict(zip(*G[G.variant == 'bag:post'][['molecule_id', 'smiles']].astype(str).values.T))
    meta = json.load(open(os.path.join(od, 'p074_meta.json')))
    res['downstream_e180_400'] = dict(n=len(sv), post_equal_gate0_bag=sum(sv[m] == gv[m] for m in sv), identity=meta['identity_control'],
                                      health=meta['d7']['health_ok'], secs=round(time.time() - t, 1))
    print('[p074 smoke] downstream', json.dumps(res['downstream_e180_400']), flush=True)
    os.makedirs(EV, exist_ok=True)
    pd.DataFrame([dict(variant='p74:post', panel='e180_400', molecule_id=m, smiles=s) for m, s in sv.items()]).to_parquet(
        os.path.join(EV, 'smoke_final.parquet'), index=False)
    ok = (res['health_commit']['ok'] and res['health_commit']['raised'] is None and res['health_commit']['submission_csv_exists']
          and res['health_hidden']['ok'] and not clash
          and all(v['raised'] and not v['submission_csv_exists'] for v in res['inject'].values())
          and res['downstream_e180_400']['post_equal_gate0_bag'] == res['downstream_e180_400']['n']
          and not any(v['n_mismatch'] for v in meta['identity_control'].values()))
    res['SMOKE_OK'] = bool(ok)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p074 smoke]', 'SMOKE_OK' if ok else 'SMOKE_FAIL', flush=True)
    assert ok


if __name__ == '__main__':
    main()
