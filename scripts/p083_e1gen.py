"""PROP-083 gate 0 (記述): 攻めの本線 casmi26-p071-src の engine 1 の class-3 生成の親の数 (EngineCfg.gen_n_analog、既定 6) を変えて
engine 1 の list を作り直し、後段 (cell 15 後半〜最終) は PROP-076/079 の再生の仕組みで通す。規則 experiments/evidence/p083-prereg/rules.json。

stage engine (GPU, .venv_fwd = 主 rdkit 2025.3.6): 提出 NB のセルを exec — cell 1 (設定、主 rdkit の pip は飛ばす)・cell 3 (SMOKE 切り替え、
  RERUN=1 で全分子)・cell 7 (engine のコード、spec cache は共有の作り済みを symlink)・cell 8 (engine と ranker) → cell 9 (全分子の base list、
  μ pop の並べ替えまで) を腕ごとに exec。cell 9 への足し方は記録の行だけ (分子の絞り込み・生成物と親の数・時間)。腕 = (gen_n_analog, gen_max_total)。
  親あたりの上限 60・許容 0.004 Da・最大 2 段・sim ≥ 0.3 は変えない。
出力: data/processed/p083/engine/<panel>/<chunk>/p083_engine.pkl ({arm: {mid: dict(smis, keys, lib_max, scs, forms, gen, n_par, n_an, n_cand, t)}})
usage:
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p083_e1gen.py --stage engine \
      --panel e180_rest1172 --chunk 0/2 [--arms n6,n12,n20,n30,n20c] [--only mid1,mid2]
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src/casmi26-p071.ipynb')
OUT = os.path.join(ROOT, 'data/processed/p083')
ASSETS = {'casmi26-p071-assets': 'data/processed/kaggle_assets/casmi26-p071-assets',
          'casmi26-p026-pctier': 'data/processed/kaggle_assets/casmi26-p026-pctier'}
COMP_NAME = 'enveda-CASMI26-molecule-id-mass-spectra'
SPEC_SRC = os.path.join(ROOT, 'data/processed/p042/local/mb116/kroot/kaggle/working/work')   # 3 panel で md5 一致 (train 全体から)
SPEC_FILES = ('spec_it.npy', 'spec_meta.parquet', 'spec_mz.npy', 'spec_off.npy')
# 腕 = (gen_n_analog, gen_max_total)。主の格子は合計の上限を親あたり 25 本で伸ばす (6 → 150 = 今の本線)。n20c = 合計の上限を 150 のまま (切り分け用)
ARMS = {'n6': (6, 150), 'n12': (12, 300), 'n20': (20, 500), 'n30': (30, 750), 'n20c': (20, 150)}
PANELS = ('mb116', 'e180_400', 'e180_rest1172')

C1_PIP = "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)"
C1_PIP_NEW = "r = subprocess.CompletedProcess([], 0, '[p083] 主 rdkit の pip install は飛ばす (.venv_fwd は元から 2025.03.6)', '')"
C7_BUILD = "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')"
C7_BUILD_NEW = "assert all(os.path.exists(f'work/{_f}') for _f in P83_SPEC), '[p083] 共有 spec cache が無い'   # build_spec_cache は共有の作り済み"
C9 = [
    ("mols = list(te.groupby('molecule_id', sort=False))",
     "mols = [x for x in te.groupby('molecule_id', sort=False) if x[0] in P83_ONLY]", 1),
    ("for gi, (mid, sub) in enumerate(mols):\n",
     "for gi, (mid, sub) in enumerate(mols):\n    _t83 = time.time()\n", 1),
    ("            C, X, F, names, info = V.run(spectra, target)\n",
     "            C, X, F, names, info = V.run(spectra, target)\n"
     "            P83_REC[mid] = dict(gen=[(g['smiles'], g['key'], int(g['parent'])) for g in (E._last_gen or [])],\n"
     "                                n_par=sum(1 for a in (E._last_an or []) if a[1] >= E.cfg.gen_min_sim), n_an=len(E._last_an or []),\n"
     "                                n_cand=int(len(C.pid)))\n", 1),
    ("    BASE[mid] = (smis, keys, lib_max, scs, forms)\n",
     "    BASE[mid] = (smis, keys, lib_max, scs, forms)\n    P83_T[mid] = time.time() - _t83\n", 1),
]


def code_cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def one(cells, head):
    i = [k for k, c in enumerate(cells) if c.startswith(head)]
    assert len(i) == 1, (head, i)
    return i[0]


def sub(src, old, new, n):
    assert src.count(old) == n, (old[:70], src.count(old))
    return src.replace(old, new)


def setup(kroot, panel):
    inp = os.path.join(kroot, 'kaggle', 'input'); wk = os.path.join(kroot, 'kaggle', 'working')
    os.makedirs(inp, exist_ok=True); os.makedirs(os.path.join(wk, 'work'), exist_ok=True)
    comp = os.path.join(ROOT, 'data/processed/p033/panels', panel)
    for name, rel in list(ASSETS.items()) + [(COMP_NAME, comp)]:
        dst = os.path.join(inp, name); src = os.path.abspath(rel if os.path.isabs(rel) else os.path.join(ROOT, rel))
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    for f in SPEC_FILES:
        dst = os.path.join(wk, 'work', f)
        if not os.path.islink(dst):
            os.symlink(os.path.join(SPEC_SRC, f), dst)
    return wk


def stage_engine(a):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import pandas as pd
    k, n = map(int, a.chunk.split('/'))
    od = os.path.join(OUT, 'engine', a.panel, f'c{k}of{n}' if not a.only else 'smoke')
    outp = os.path.join(od, 'p083_engine.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    kroot = os.path.join(od, 'kroot')
    wk = setup(kroot, a.panel)
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'test.parquet'), columns=['molecule_id'])
    mids = list(dict.fromkeys(te.molecule_id.astype(str)))
    only = mids[k::n] if not a.only else a.only.split(',')
    cells = code_cells()
    kp = os.path.join(kroot, 'kaggle') + '/'
    c1 = sub(cells[1], C1_PIP, C1_PIP_NEW, 1)
    c3 = cells[3]
    c7 = sub(cells[7], C7_BUILD, C7_BUILD_NEW, 1)
    c8 = cells[8]
    c9 = cells[9]
    assert c1.startswith('# CASMI26 v4n') and c3.startswith('# SMOKE switch') and c7.startswith('# v1 engine code') and c8.startswith('# v1 engine exactly')
    assert c9.startswith('# all molecules -> base lists')
    for old, new, cnt in C9:
        c9 = sub(c9, old, new, cnt)
    c1, c3, c7, c8, c9 = [c.replace('/kaggle/', kp) for c in (c1, c3, c7, c8, c9)]
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'P83_SPEC': SPEC_FILES}
    t0 = time.time()
    for i, src in (('c1', c1), ('c3', c3), ('c7', c7), ('c8', c8)):
        exec(compile(src, f'p083:{i}', 'exec'), ns)
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda', (ns['IS_RERUN'], ns['dev'])
    E = ns['E']
    assert (E.cfg.gen_n_analog, E.cfg.gen_max_total, E.cfg.gen_max_per_parent, E.cfg.gen_min_sim, E.cfg.gen_tol_da, E.cfg.generate) == (6, 150, 60, 0.3, 0.004, True), \
        '本線の生成の定数が想定 (6, 150, 60, 0.3, 0.004) と違う'
    assert E.cfg.n_analog >= max(v[0] for v in ARMS.values()), E.cfg.n_analog
    t_setup = time.time() - t0
    res, meta = {}, dict(panel=a.panel, chunk=a.chunk, n_mol=len(only), setup_s=round(t_setup, 1), arms={})
    for arm in a.arms.split(','):
        na, mt = ARMS[arm]
        E.cfg.gen_n_analog, E.cfg.gen_max_total = na, mt
        ns.update(P83_ONLY=set(only), P83_REC={}, P83_T={})
        t1 = time.time()
        exec(compile(c9, f'p083:c9:{arm}', 'exec'), ns)
        B, REC, T = ns['BASE'], ns['P83_REC'], ns['P83_T']
        assert set(B) == set(only), (arm, len(B), len(only))
        assert ns['n_err'] == 0, f'{arm}: engine の ERROR {ns["n_err"]}'
        res[arm] = {m: dict(smis=list(B[m][0]), keys=list(B[m][1]), lib_max=float(B[m][2]), scs=list(B[m][3]), forms=list(B[m][4]),
                            t=float(T[m]), **REC.get(m, dict(gen=[], n_par=0, n_an=0, n_cand=0))) for m in only}
        meta['arms'][arm] = dict(gen_n_analog=na, gen_max_total=mt, secs=round(time.time() - t1, 1),
                                 n_gen=int(sum(len(v['gen']) for v in res[arm].values())),
                                 n_cap=int(sum(len(v['gen']) >= mt for v in res[arm].values())))
        print(f'[p083 engine] {a.panel} {a.chunk} {arm} {json.dumps(meta["arms"][arm])}', flush=True)
        pickle.dump(dict(res=res, meta=meta), open(outp + '.part', 'wb'))
    meta['secs'] = round(time.time() - t0, 1)
    import torch
    meta['gpu'] = torch.cuda.get_device_name(0)
    pickle.dump(dict(res=res, meta=meta), open(outp, 'wb'))
    os.remove(outp + '.part')
    print(f'[p083 engine] DONE {json.dumps(meta)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['engine'])
    ap.add_argument('--panel', choices=PANELS)
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    {'engine': stage_engine}[a.stage](a)
