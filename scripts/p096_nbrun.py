"""提出 NB (現行の 31〜32 code cell の系統: p086 / p097 / p096) を手元で、セルの順にそのまま exec する runner (PROP-096 段 2)。

用途: (1) class 1 の模擬を最終の水準で測る (J-np の query、library = train から np-examples の行を除いた comp。scripts/p093_diag.py --stage comp)
      (2) 提出物そのものの offline smoke (可視 12 の commit の分岐・hidden の分岐)
他の部品の腕を差し込める形: 腕 = NB (セルの文字列) の違い。共通の前段 (engine 1 の cell 17 = 分子ごとの V.run、PubChem の枠に依らない) は
1 回目の run で --capture し、2 回目以降の腕は --inject でその保存物を読む (セルを exec しない)。

元のコードセルは文字列の置き換えだけで動かす (一致数を assert、p033_local の型):
  - '/kaggle/' → <work>/kroot/kaggle/ (input は資産のシンボリックリンク、working は実 dir、cwd も working)
  - cell 3 : 主プロセスへの rdkit wheel の pip install を飛ばす (.venv_fwd は元から 2025.03.6、共有 venv を書き換えない)
  - cell 10: engine 2 の workers=os.cpu_count() → affinity のコア数 (run_limited の上限を守る)
  - cell 19・N1: _claw_preseed_site (pip、cp313 の rdkit) → p033_local の _p033_preseed_site (uv、同梱 cp312 = .venv_fwd の版)
  - IPython の In (cell 25 の commit の分岐が実行済みのセルの文字列を探す) を名前空間に用意する
--capture '<見出し>' : そのセルの後で、セルが新たに束縛した名前のうち pickle できるものと乱数の状態を <work>/capture/<n>.pkl に (できない名前は記録)
--inject '<見出し>=<pkl>': そのセルを exec せず、保存物の名前と乱数の状態を戻す (見出しの文字列が保存時と同じことを sha256 で assert)
出力: <work>/kroot/kaggle/working/ (submission.csv・各健全性 json)、<work>/run.json (セルごとの秒・例外)、<work>/run.log
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \\
     --nb data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb --comp data/processed/p093/diag/jnp_c1/comp \\
     --work data/processed/p096/c1/none --capture '# all molecules -> base lists'
"""
import argparse, hashlib, json, os, pickle, random, sys, time, traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
COMP_NAME = 'enveda-CASMI26-molecule-id-mass-spectra'
INPUTS = {'casmi26-p071-assets': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets'),
          'casmi26-p026-pctier': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p026-pctier'),
          'casmi26-pubchemlite-cc0-candidate-fingerprints': os.path.join(MAIN, 'external/pubchemlite_fa/files')}
PIP_OLD = "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)"
PIP_NEW = "r = subprocess.CompletedProcess([], 0, '[p096 local] 主 rdkit の pip install は飛ばす (venv は元から 2025.03.6)', '')"
PRESEED_OLD = "    _claw_preseed_site(ICE_PKG, '/kaggle/working/ice_site')\n"
PRESEED_NEW = "    _p033_preseed_site(ICE_PKG, '/kaggle/working/ice_site')  # [p096 local] 同梱 cp312 wheel を uv で (p033_local と同じ)\n"


def code_cells(nb_path):
    nb = json.load(open(nb_path))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def patched(cells, kroot):
    from p033_local import PRESEED
    cells = list(cells)
    i3 = one(cells, '# CASMI26 v4n')
    assert cells[i3].count(PIP_OLD) == 1
    cells[i3] = cells[i3].replace(PIP_OLD, PIP_NEW)
    i10 = one(cells, '# Our engine (two-ranker + BIO + AFIX) in a subprocess')
    assert cells[i10].count('workers=os.cpu_count()') == 1
    cells[i10] = cells[i10].replace('workers=os.cpu_count()', 'workers=len(os.sched_getaffinity(0))')
    i19 = one(cells, '# --- CLAW FIX')
    assert cells[i19].count(PRESEED_OLD) == 1
    cells[i19] = PRESEED + cells[i19].replace(PRESEED_OLD, PRESEED_NEW)
    k = os.path.join(kroot, 'kaggle') + '/'
    return [c.replace('/kaggle/', k) for c in cells]


def setup(work, comp, extra):
    kroot = os.path.abspath(os.path.join(work, 'kroot'))
    inp, wk = os.path.join(kroot, 'kaggle', 'input'), os.path.join(kroot, 'kaggle', 'working')
    os.makedirs(inp, exist_ok=True); os.makedirs(wk, exist_ok=True)
    links = dict(INPUTS, **{COMP_NAME: os.path.abspath(comp)}, **extra)
    for name, src in links.items():
        src = str(Path(src).resolve())
        assert os.path.isdir(src), src
        dst = os.path.join(inp, name)
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    for f in ('test.parquet', 'sample_submission.csv', 'train.parquet'):
        assert os.path.exists(os.path.join(comp, f)), f
    return kroot, wk


class Tee:
    def __init__(self, *fs):
        self.fs = fs

    def write(self, s):
        for f in self.fs:
            f.write(s)
        return len(s)

    def flush(self):
        for f in self.fs:
            f.flush()


def _rng_state():
    st = dict(np=None, py=random.getstate(), torch=None)
    import numpy as np
    st['np'] = np.random.get_state()
    try:
        import torch
        st['torch'] = torch.get_rng_state()
    except Exception:
        pass
    return st


def _rng_set(st):
    import numpy as np
    random.setstate(st['py']); np.random.set_state(st['np'])
    if st.get('torch') is not None:
        import torch
        torch.set_rng_state(st['torch'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nb', required=True)
    ap.add_argument('--comp', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--input', action='append', default=[], help='追加の /kaggle/input/<name>=<dir> (例 casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q)')
    ap.add_argument('--capture', action='append', default=[], help='このセル (見出しの先頭一致) の後で束縛した名前を保存')
    ap.add_argument('--inject', action='append', default=[], help="'<見出し>=<pkl>': このセルを exec せず保存物を戻す")
    ap.add_argument('--stop-after', default='', help='このセル (見出し) の後で止める (smoke の途中まで)')
    ap.add_argument('--soft', action='append', default=[],
                    help="'<見出し>=<許す失敗の repr>': このセルの AssertionError が、その文言と値 (none の run.json の error と同じ) と完全に一致するときだけ"
                         "記録して続ける。違う失敗は落とす (panel の性質で外れる健全性の閾値、例: jnp_c1 の ICE の被覆)")
    ap.add_argument('--soft-from', default='', help='許す失敗の repr を、基準の腕の run.json (error か soft_fail[0].error) から読む。--soft は見出しだけでよい')
    a = ap.parse_args()
    a.nb, a.comp = str(Path(a.nb).resolve()), str(Path(a.comp).resolve())
    a.inject = [x.rsplit('=', 1)[0] + '=' + str(Path(x.rsplit('=', 1)[1]).resolve()) for x in a.inject]
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    os.makedirs(a.work, exist_ok=True)
    work = str(Path(a.work).resolve())    # worktree の data/ は main へのリンク → 実体のパスで (worktree を閉じても残る)
    assert not os.path.exists(os.path.join(work, 'run.json')), f'{work} に run.json が既にある (別の dir に)'
    extra = {k: str(Path(v).resolve()) for k, v in (x.split('=', 1) for x in a.input)}
    kroot, wk = setup(work, a.comp, extra)
    raw = code_cells(a.nb)
    cells = patched(raw, kroot)
    cap = {one(raw, h): h for h in a.capture}
    inj = {}
    for x in a.inject:
        h, p = x.rsplit('=', 1)
        inj[one(raw, h)] = (h, p)
    stop = one(raw, a.stop_after) if a.stop_after else None
    soft = {}
    ref_err = None
    if a.soft_from:
        R0 = json.load(open(a.soft_from))
        ref_err = R0.get('error') or (R0.get('soft_fail') or [{}])[0].get('error')
        assert ref_err and ref_err.startswith('AssertionError'), f'基準の run.json に許す失敗が無い: {a.soft_from}'
    for x in a.soft:
        h, _, e = x.partition('=')
        e = e or ref_err
        assert e, f'--soft {h!r} の許す失敗が決まっていない (=<repr> か --soft-from)'
        soft[one(raw, h)] = (h, e)
    log = open(os.path.join(work, 'run.log'), 'a')
    out0 = sys.stdout
    sys.stdout = Tee(out0, log)
    sys.stderr = Tee(sys.__stderr__, log)
    os.chdir(wk)
    ns = dict(__name__='__main__', In=[''], _ih=[''])
    rec = dict(soft=[dict(head=h, expected=e) for h, e in soft.values()], nb=os.path.abspath(a.nb), nb_sha256=hashlib.sha256(open(a.nb, 'rb').read()).hexdigest(), comp=os.path.abspath(a.comp),
               inputs=extra, capture=list(cap.values()), inject={str(k): v for k, v in inj.items()}, cells=[], ok=False)
    T = time.time()
    try:
        for i, (c0, c) in enumerate(zip(raw, cells)):
            t0 = time.time()
            head = c0.split('\n', 1)[0][:100]
            ns['In'].append(c); ns['_ih'] = ns['In']
            if i in inj:
                h, p = inj[i]
                D = pickle.load(open(p, 'rb'))
                assert D['cell_sha256'] == hashlib.sha256(c0.encode()).hexdigest(), f'cell {i} の文字列が保存時と違う ({h})'
                ns.update(D['names'])
                _rng_set(D['rng'])
                print(f'[p096 nbrun] cell {i} inject {p} names {len(D["names"])} (保存できなかった名前 {D["skipped"]})', flush=True)
                rec['cells'].append(dict(i=i, head=head, secs=round(time.time() - t0, 1), inject=p))
                continue
            before = {k: id(v) for k, v in ns.items()}
            print(f'[p096 nbrun] === cell {i} {head} ({time.time() - T:.0f}s)', flush=True)
            try:
                exec(compile(c, f'nbcell{i}', 'exec'), ns)
            except AssertionError as e:
                if i not in soft or repr(e)[:1000] != soft[i][1][:1000]:
                    raise
                rec.setdefault('soft_fail', []).append(dict(i=i, head=head, error=repr(e)[:1000], matched_expected=True))
                print(f'[p096 nbrun] cell {i} の AssertionError を記録して続ける (--soft): {e!r}'[:600], flush=True)
            rec['cells'].append(dict(i=i, head=head, secs=round(time.time() - t0, 1)))
            if i in cap:
                names, skipped = {}, []
                for k, v in ns.items():
                    if k.startswith('__') or (k in before and before[k] == id(v)) or k in ('In', '_ih'):
                        continue
                    try:
                        pickle.dumps(v, protocol=4)
                        names[k] = v
                    except Exception:
                        skipped.append(k)
                od = os.path.join(work, 'capture'); os.makedirs(od, exist_ok=True)
                p = os.path.join(od, f'cell{i}.pkl')
                pickle.dump(dict(cell=i, head=cap[i], cell_sha256=hashlib.sha256(c0.encode()).hexdigest(), names=names, skipped=sorted(skipped),
                                 rng=_rng_state()), open(p, 'wb'), protocol=4)
                print(f'[p096 nbrun] cell {i} capture {p} names {sorted(names)} skipped {sorted(skipped)}', flush=True)
                rec['cells'][-1].update(capture=p, names=sorted(names), skipped=sorted(skipped))
            if stop is not None and i == stop:
                print(f'[p096 nbrun] stop after cell {i}', flush=True)
                break
        rec['ok'] = True
    except BaseException as e:   # noqa: BLE001 — 記録してから落とす
        rec['error'] = repr(e)[:2000]
        rec['traceback'] = traceback.format_exc()[-4000:]
        print('[p096 nbrun] FAILED', rec['error'], flush=True)
        traceback.print_exc()
    rec['secs'] = round(time.time() - T, 1)
    sys.stdout = out0
    json.dump(rec, open(os.path.join(work, 'run.json'), 'w'), indent=1, default=str, ensure_ascii=False)
    print(f'[p096 nbrun] {"DONE" if rec["ok"] else "FAILED"} {rec["secs"]}s', flush=True)
    if not rec['ok']:
        sys.exit(1)


if __name__ == '__main__':
    main()
