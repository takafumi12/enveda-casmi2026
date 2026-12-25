"""PROP-033 S0: 公開 v180 の NB を手元で、セルの順にそのまま exec する runner (部品解析の土台)。

元のコードセルは文字列の置き換えだけで動かす。置き換えは下の PATCHES で全部 (一致数を assert):
  - '/kaggle/' → <work>/kroot/kaggle/ (input は private 資産 2 個と comp dir のシンボリックリンク、working は実 dir)
  - cell 2: 主プロセスへの rdkit wheel の pip install を飛ばす (.venv_fwd は元から 2025.03.6 = 作者の主 rdkit。共有 venv を書き換えない)
  - cell 6: engine 2 の workers=os.cpu_count() → affinity のコア数 (run_limited の上限を守る)
  - cell 15: _claw_preseed_site (cp313 用の差し替え) の代わりに _p033_preseed_site: 同梱の cp312 wheel をそのまま uv pip で site に入れる
    (= 作者 Ahmed の v6a と同じ中身。.venv_fwd には pip が無く、ice_runner.install_site の pip が失敗するため)
--capture で、部品解析 (S2) 用に段の中間物 (BASE・ENG・PC・ICE/GL・v4・融合前後) を pickle に落とす。
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
         .venv_fwd/bin/python scripts/p033_local.py --comp data/raw --work data/processed/p033/local/commit12 [--rerun] [--capture]
"""
import argparse, json, os, pickle, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NBS = {'v180': os.path.join(ROOT, 'data/external/pub433/rajrajak99__casmi26-apex-v180-sovereign-titan/v1.ipynb'),
       'b421': os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')}   # b421 = 部品解析の端点の実走 (B1 b)
NB = NBS['v180']
ASSETS = {'casmi26-p026-b420-assets': 'data/processed/kaggle_assets/casmi26-p026-b420-assets',
          'casmi26-p026-pctier': 'data/processed/kaggle_assets/casmi26-p026-pctier'}
COMP_NAME = 'enveda-CASMI26-molecule-id-mass-spectra'

# (コードセルの番号 (0 始まり、code セルだけで数える), 元の文字列, 置き換え, 一致数)
PATCHES = [
    (0, "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)",
        "r = subprocess.CompletedProcess([], 0, '[p033 local] 主 rdkit の pip install は飛ばす (venv は元から 2025.03.6)', '')", 1),
    (2, "workers=os.cpu_count()", "workers=len(os.sched_getaffinity(0))", 1),
    (7, "    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')\n",
        "    _p033_preseed_site(ICE_PKG, '/kaggle/working/ice_site')  # [p033 local] cp312 の同梱 wheel をそのまま (v6a と同じ)、pip の代わりに uv\n", 1),
]

# cell 15 の先頭に足す: ice_runner.install_site と同じ site を作る (.venv_fwd には pip が無いので uv pip で入れ、同じ marker を書く)
PRESEED = '''def _p033_preseed_site(pkg, site):
    import glob as _g, os as _o, shutil as _s, subprocess as _sp, sys as _sys
    srcs = sorted(_g.glob(_o.path.join(pkg, 'wheels', '*.whl.ice')) + _g.glob(_o.path.join(pkg, 'wheels', '*.whl')))
    want = '\\n'.join(_o.path.basename(w) for w in srcs)
    mark = _o.path.join(site, '.ice_site_ok')
    if _o.path.exists(mark) and open(mark).read() == want:
        return
    wdir = _o.path.join(site, '.wheels'); _o.makedirs(wdir, exist_ok=True)
    whl = []
    for w in srcs:
        dst = _o.path.join(wdir, _o.path.basename(w)[:-4] if w.endswith('.ice') else _o.path.basename(w))
        _s.copyfile(w, dst); whl.append(dst)
    r = _sp.run(['uv', 'pip', 'install', '--python', _sys.executable, '--no-index', '--no-deps', '--no-compile', '--target', site] + whl,
                stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True)
    print('[p033 local] site preseed rc', r.returncode, (r.stdout or '')[-300:], flush=True)
    assert r.returncode == 0, r.stdout
    _s.rmtree(wdir, ignore_errors=True)
    open(mark, 'w').write(want)
'''

# --capture: 段の終わりで globals から拾う名前 (無いものは飛ばす)
CAPTURE = {2: ['ENG'], 3: ['PC'], 6: ['BASE', 'n_err', 'n_pp', 'n_recon', 'POOLPOP_MU', 'mols'],
           7: ['ICE_SCORES', 'GL_SCORES', 'items', 'gl_items', 'ICE_LAM', 'GL_LAM'],
           8: ['stats', 'S_TAU', 'POP_TAU', 'REL_TH', 'SLOTS_AGG', 'SLOTS_GENTLE'],
           9: ['fs', 'n_lib_shield', 'n_consensus_shield', 'n_backfill', 'n_pool_fill', 'changed', 'n_ice', 'DREAMS_DIR']}


def code_cells(nb_path=NB):
    nb = json.load(open(nb_path))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def patched(kroot, nb_path=NB):
    cells = code_cells(nb_path)
    assert len(cells) == 10, len(cells)
    for ci, old, new, n in PATCHES:
        assert cells[ci].count(old) == n, (ci, old[:60], cells[ci].count(old))
        cells[ci] = cells[ci].replace(old, new)
    cells[7] = PRESEED + cells[7]
    k = os.path.join(kroot, 'kaggle') + '/'
    return [c.replace('/kaggle/', k) for c in cells]


def setup(work, comp):
    kroot = os.path.abspath(os.path.join(work, 'kroot'))
    inp = os.path.join(kroot, 'kaggle', 'input'); wk = os.path.join(kroot, 'kaggle', 'working')
    os.makedirs(inp, exist_ok=True); os.makedirs(wk, exist_ok=True)
    for name, rel in list(ASSETS.items()) + [(COMP_NAME, comp)]:
        dst = os.path.join(inp, name); src = os.path.abspath(rel if os.path.isabs(rel) else os.path.join(ROOT, rel))
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    for f in ('test.parquet', 'train.parquet', 'sample_submission.csv'):
        assert os.path.exists(os.path.join(inp, COMP_NAME, f)), f
    return kroot, wk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', required=True, help='test.parquet・train.parquet・sample_submission.csv のある dir')
    ap.add_argument('--work', required=True)
    ap.add_argument('--rerun', action='store_true', help='KAGGLE_IS_COMPETITION_RERUN=1 (全分子・本番の予算)')
    ap.add_argument('--capture', action='store_true')
    ap.add_argument('--stop-after', type=int, default=9, help='このコードセル番号まで実行')
    ap.add_argument('--nb', choices=sorted(NBS), default='v180')
    a = ap.parse_args()
    kroot, wk = setup(a.work, a.comp)
    os.chdir(wk)
    if a.rerun:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = patched(kroot, NBS[a.nb])
    ns = {'__name__': '__main__'}
    timing, cap = {}, {}
    for i, src in enumerate(cells[:a.stop_after + 1]):
        t = time.time()
        print(f'[p033 local] ==== code cell {i} start', flush=True)
        try:
            exec(compile(src, f'v180_code{i}', 'exec'), ns)
        except Exception:
            traceback.print_exc()
            json.dump(dict(failed_cell=i, timing=timing), open(os.path.join(wk, 'p033_local_run.json'), 'w'), indent=1)
            raise
        timing[i] = round(time.time() - t, 1)
        print(f'[p033 local] ==== code cell {i} done {timing[i]}s', flush=True)
        if a.capture and i in CAPTURE:
            for k in CAPTURE[i]:
                if k in ns:
                    cap[k] = ns[k]
            pickle.dump(cap, open(os.path.join(wk, 'p033_capture.pkl'), 'wb'))
    import rdkit
    json.dump(dict(nb=a.nb, timing=timing, rdkit_main=rdkit.__version__, python=sys.version.split()[0], rerun=a.rerun,
                   comp=a.comp, patches=[(c, o[:80]) for c, o, _, _ in PATCHES]), open(os.path.join(wk, 'p033_local_run.json'), 'w'), indent=1)
    print('[p033 local] DONE', timing, flush=True)


if __name__ == '__main__':
    main()
