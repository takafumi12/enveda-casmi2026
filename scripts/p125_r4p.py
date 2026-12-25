"""PROP-125 R4′ (rules.json R4_prime): Kaggle の CPU の上で保存した C の表に重み 16 本で推論 → 手元と比べる (GPU の前)。
src の CPU の版 1 は cell 0 の GPU ガードで止まる (焼いた NB を変えない) ので、同じ docker image・同じ Dataset casmi26-p125-c を付けた
CPU だけの script kernel `kanekotakafumi/casmi26-p125-r4p` で行う。C の表は smoke の final の visible (12 分子) と e180_b (400 分子) を
private Dataset `kanekotakafumi/casmi26-p125-r4p` に置く (git 外・公開しない)。
  build   : Dataset の木と kernel の dir を作る (data/processed/kaggle_assets/casmi26-p125-r4p・data/processed/kaggle_push/casmi26-p125-r4p)
  local   : 手元の lightgbm で同じ推論 (保存の p_ 列の再生 = 入力の identity control) → data/processed/p125/r4p/local/
  compare : kernel の出力 (data/processed/p125/r4p/kout) と手元を比べる → experiments/evidence/p125-web-check/r4prime.json
線 (Kaggle の出力を見る前に固定、2026-11-04): 点は float64 の相対 1e-12 (|a−b| ≤ 1e-12·max(|a|,|b|)、S1 の dtype の許容)、
25 本の順は全分子で文字列一致、kernel の中の 2 回は点がビット一致かつ順が一致。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p125_r4p.py {build|local|compare}
"""
import hashlib, json, os, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parent.parent
P = (WT / 'data').resolve() / 'processed'
FIN = P / 'p125/final'
LANES = {'visible': FIN / 'visible/kroot/kaggle/working/p125/ctab.parquet',
         'e180_b': FIN / 'e180_b/kroot/kaggle/working/p125/ctab.parquet'}
CTREE = P / 'kaggle_assets/casmi26-p125-c/casmi26-p125-c'
RTREE = P / 'kaggle_assets/casmi26-p125-r4p/casmi26-p125-r4p'
KDIR = P / 'kaggle_push/casmi26-p125-r4p'
SRC_META = P / 'kaggle_push/casmi26-p125b-src/kernel-metadata.json'
OUT = P / 'p125/r4p'
EV = WT / 'experiments/evidence/p125-web-check'
REL_TOL = 1e-12
DS = 'kanekotakafumi/casmi26-p125-r4p'
KID = 'kanekotakafumi/casmi26-p125-r4p-cpu'   # script 型の push は 409 (11-04) → src と同じ notebook 型・competition_sources 付きに


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build():
    if RTREE.exists():
        shutil.rmtree(RTREE)
    RTREE.mkdir(parents=True)
    files = {}
    for ln, src in LANES.items():
        dst = RTREE / f'ctab_{ln}.parquet'
        shutil.copyfile(src, dst); files[dst.name] = sha256(dst)
    json.dump(dict(files=files, prop='PROP-125 R4′', source={k: str(v) for k, v in LANES.items()}), open(RTREE / 'r4p_manifest.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p125-r4p', id=DS, licenses=[dict(name='other')],
                   description='PROP-125 R4-prime: private check inputs (our own intermediate re-ranker tables) for a CPU-only consistency check. Not for sharing.'),
              open(RTREE / 'dataset-metadata.json', 'w'), indent=1)
    if KDIR.exists():
        shutil.rmtree(KDIR)
    KDIR.mkdir(parents=True)
    shutil.copyfile(WT / 'scripts/p125_r4p_kernel.py', KDIR / 'p125_r4p_kernel.py')
    src = open(KDIR / 'p125_r4p_kernel.py').read()
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
              cells=[dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))])
    json.dump(nb, open(KDIR / 'casmi26-p125-r4p-cpu.ipynb', 'w'), ensure_ascii=False, indent=1)
    sm = json.load(open(SRC_META))
    meta = dict(id=KID, title=KID.split('/')[1], code_file='casmi26-p125-r4p-cpu.ipynb', language='python', kernel_type='notebook', is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=['kanekotakafumi/casmi26-p125-c', DS], kernel_sources=[], competition_sources=sm['competition_sources'], model_sources=[],
                docker_image=sm['docker_image'])
    json.dump(meta, open(KDIR / 'kernel-metadata.json', 'w'), indent=1)
    rep = dict(r4p_tree=str(RTREE), r4p_manifest_sha=sha256(RTREE / 'r4p_manifest.json'), files=files, kernel_dir=str(KDIR),
               kernel_sha=sha256(KDIR / 'p125_r4p_kernel.py'), docker_image=sm['docker_image'], rel_tol=REL_TOL,
               line='点は float64 相対 1e-12・25 本の順は全分子で文字列一致・kernel の 2 回はビット一致 (Kaggle の出力を見る前に固定)')
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(EV / 'r4prime_build.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False)[:600])


def _load_c():
    import lightgbm as lgb
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CTREE))
    from c125 import feat as CF
    sys.path.remove(str(CTREE))
    assert os.path.realpath(CF.__file__).startswith(os.path.realpath(CTREE) + os.sep), CF.__file__
    B = {a: [lgb.Booster(model_file=str(CTREE / 'models' / f'{a}_s{s}.txt')) for s in CF.SEEDS] for a in CF.ARMS}
    CF.check_boosters(B)
    return CF, B, lgb.__version__


def local():
    CF, B, ver = _load_c()
    (OUT / 'local').mkdir(parents=True, exist_ok=True)
    rep = dict(lightgbm=ver, lanes={})
    for ln in LANES:
        F = pd.read_parquet(RTREE / f'ctab_{ln}.parquet')
        o = pd.DataFrame({'molecule_id': F.molecule_id.values, 'key': F.key.values}); lists = {}
        r = {}
        for a in CF.ARMS:
            p = CF.predict_agg(B[a], F, CF.ARMS[a])
            o[f'p_{a}'] = p
            lists[a] = {str(m): l for m, l in CF.order(F, p).items()}
            st = {str(m): l for m, l in CF.order(F, F[f'p_{a}'].values).items()}
            r[a] = dict(max_abs_vs_saved=float(np.abs(p - F[f'p_{a}'].values).max()), lists_eq_saved=lists[a] == st)
        o.to_parquet(OUT / f'local/r4p_{ln}.parquet', index=False)
        json.dump(lists, open(OUT / f'local/r4p_lists_{ln}.json', 'w'))
        rep['lanes'][ln] = dict(n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), identity=r)
        print(ln, rep['lanes'][ln])
    for ln, v in rep['lanes'].items():
        for a, x in v['identity'].items():
            assert x['max_abs_vs_saved'] == 0 and x['lists_eq_saved'], ('手元の再推論が保存の p_ と違う (入力の identity が崩れた)', ln, a, x)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(EV / 'r4prime_local.json', 'w'), ensure_ascii=False, indent=1)


def compare():
    K = OUT / 'kout'
    info = json.load(open(K / 'r4p_info.json'))
    built = json.load(open(EV / 'r4prime_build.json'))
    assert info['r4p_files'] == built['files'], ('kernel が読んだ C の表が build と違う', info['r4p_files'], built['files'])
    rep = dict(kaggle={k: info[k] for k in ('lightgbm', 'numpy', 'pandas', 'python', 'cpu', 'n_cpu', 'c125', 'manifest_sha', 'secs')},
               local_lightgbm=json.load(open(EV / 'r4prime_local.json'))['lightgbm'], rel_tol=REL_TOL, lanes={})
    ok = True
    for ln in LANES:
        L = pd.read_parquet(OUT / f'local/r4p_{ln}.parquet'); W = pd.read_parquet(K / f'r4p_{ln}.parquet')
        assert len(L) == len(W) and (L.molecule_id.values == W.molecule_id.values).all() and (L.key.values == W.key.values).all(), ('行が違う', ln)
        ll = json.load(open(OUT / f'local/r4p_lists_{ln}.json')); wl = json.load(open(K / f'r4p_lists_{ln}.json'))
        r = {}
        for a in ll:
            a1, a2, b = W[f'p_{a}_r1'].values, W[f'p_{a}_r2'].values, L[f'p_{a}'].values
            d = np.abs(a1 - b); rel = d / np.maximum(np.maximum(np.abs(a1), np.abs(b)), 1e-300)
            nmol_l = sum(wl[f'{a}_r1'].get(m) != v for m, v in ll[a].items()) + len(set(wl[f'{a}_r1']) - set(ll[a]))
            x = dict(max_abs=float(d.max()), max_rel=float(rel.max()), n_rel_gt_tol=int((rel > REL_TOL).sum()), n_bit_diff=int((a1 != b).sum()),
                     n_mol_list_diff=int(nmol_l), r1_r2_bit_eq=bool((a1 == a2).all()), r1_r2_lists_eq=wl[f'{a}_r1'] == wl[f'{a}_r2'])
            x['pass'] = x['n_rel_gt_tol'] == 0 and x['n_mol_list_diff'] == 0 and x['r1_r2_bit_eq'] and x['r1_r2_lists_eq']
            ok &= x['pass']; r[a] = x
        rep['lanes'][ln] = dict(n_rows=int(len(L)), n_mol=int(L.molecule_id.nunique()), arms=r)
        print(ln, r)
    rep['pass'] = bool(ok)
    json.dump(rep, open(EV / 'r4prime.json', 'w'), ensure_ascii=False, indent=1)
    print('R4′ pass', ok)


if __name__ == '__main__':
    {'build': build, 'local': local, 'compare': compare}[sys.argv[1]]()
