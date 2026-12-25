"""PROP-097 段 0 の入力: 提出 NB (casmi26-p097-src) の cell 19 の N1 の塊 (公開の N1A_MCE の逐語 + PROP-097 の後始末) を、そのまま
E180・MB116 の再生の入力 (p084 の土台、scripts/p086_replay.py --base p084 と同じ te・ICE・GL・候補) に GPU で回し、
n1_gl_raw.json (= NB が /kaggle/working/n1_work に書くもの) を作る。再生 (scripts/p097_replay.py) はこのファイルを NB のパスに差し替える。
NB から変えるのはパスと予算だけ (N1_WORK・ice_site・n1_gl_raw.json・N1_BUDGET 1,200 s → 40,000 s。hidden の N1 は数十分子、E180 は 1,094)。
出力: data/processed/p097/n1gl/<panel>/{n1_gl_raw.json, n1_work/, meta.json}
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_gl.py --panel e180_400 ...
"""
import argparse, contextlib, copy, hashlib, io, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
ASSET = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
SITE = os.path.join(MAIN, 'processed/p042/local/e180_400_ref/kroot/kaggle/working/ice_site')
OUT = os.path.join(MAIN, 'processed/p097/n1gl')
BEGIN, END = '# [PROP-097 N1 塊 開始]', '# [PROP-097 N1 塊 終了]'


def nb_block():
    nb = json.load(open(NB))
    cs = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    s = [c for c in cs if BEGIN in c]
    assert len(s) == 1
    s = s[0]
    blk = s[s.index(BEGIN):s.index(END) + len(END)]
    for old, new in (("'/kaggle/working/n1_work'", '__N1WORK__'), ("'/kaggle/working/ice_site'", repr(SITE)),
                     ("'/kaggle/working/n1_work/n1_gl_raw.json'", '__RAW__'), ("N1_BUDGET = 1200.0 if IS_RERUN else 600.0", "N1_BUDGET = 40000.0")):
        assert blk.count(old) == 1, old
        blk = blk.replace(old, new)
    return blk


def inputs(panel, workers):
    """再生と同じ入力 (p086_replay.py --base p084 / p086_s1_smoke.inputs と同じ作り方)"""
    import pickle
    import p079_replay as P79
    import p071_replay as R71
    cache = os.path.join(MAIN, 'processed/p097/inputs', f'{panel}.pkl')   # 腕に依らない入力の写し (作るのに 10-30 分)
    if os.path.exists(cache):
        I = pickle.load(open(cache, 'rb'))
        I['chem'], I['ice_fuse'], I['gl_fuse'] = R71._mods()
        return I
    I = P79.build_inputs(panel, workers)
    I['ENG'] = json.load(open(os.path.join(MAIN, 'processed/p084/e2/pcl', panel, 'eng_lists.json')))
    for name in ('gl', 'ice'):
        D = I['GL'] if name == 'gl' else I['ICE']
        for m, d in R71._load_add(os.path.join(MAIN, 'processed/p084/g0', panel), name).items():
            tg = D.setdefault(m, {})
            for c, v in d.items():
                if c not in tg:
                    tg[c] = v
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump({k: v for k, v in I.items() if k not in ('chem', 'ice_fuse', 'gl_fuse')}, open(cache + '.tmp', 'wb'))
    os.replace(cache + '.tmp', cache)
    return I


def main():
    import numpy as np, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append', required=True)
    a = ap.parse_args()
    blk0 = nb_block()
    gl_pkg, ice_pkg = os.path.join(ASSET, 'casmi26-glacier'), os.path.join(ASSET, 'casmi26-iceberg')
    sys.path.append(ice_pkg); sys.path.append(gl_pkg)
    import fuse as ice_fuse
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in a.panel:
        od = os.path.join(OUT, panel)
        raw = os.path.join(od, 'n1_gl_raw.json')
        if os.path.exists(raw):
            print(f'[p097 gl] {panel}: 既にある → 飛ばす', flush=True); continue
        os.makedirs(od, exist_ok=True)
        t0 = time.time()
        I = inputs(panel, workers)
        cands = {m: list(I['ICE'][m]) for m in I['mids'] if I['ICE'].get(m)}
        assert len(cands) >= 0.95 * len(I['mids']), (len(cands), len(I['mids']))
        blk = blk0.replace('__N1WORK__', repr(os.path.join(od, 'n1_work'))).replace('__RAW__', repr(raw))
        ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), hashlib=hashlib, subprocess=subprocess,
                  math=math, te=I['te'].copy(), cands=cands, GL_SCORES=copy.deepcopy(I['GL']), ICE_SCORES=I['ICE'], IS_RERUN=True,
                  ice_fuse=ice_fuse, GL_PKG=gl_pkg, ICE_PKG=ice_pkg,
                  sha256=lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest())
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            exec(compile(blk, f'p097-n1-{panel}', 'exec'), ns)
        L = log.getvalue()
        open(os.path.join(od, 'exec.log'), 'w').write(L)
        print(L[-3000:], flush=True)
        d = json.load(open(raw))
        meta = dict(panel=panel, n_mol=len(I['mids']), n1=len(d['mids']), scored=len(d['raw']), health=d['health'], stats=d['stats'],
                    secs=round(time.time() - t0, 1), driver=ns.get('N1_DRV'))
        json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
        print('[p097 gl]', json.dumps({k: v for k, v in meta.items() if k != 'driver'}, default=str), flush=True)
        if d['mids']:
            assert d['health'].startswith('N1 OK') and len(d['raw']) >= 0.9 * len(d['mids']), (d['health'], len(d['raw']), len(d['mids']))


if __name__ == '__main__':
    main()
