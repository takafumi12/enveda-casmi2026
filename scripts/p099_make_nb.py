"""PROP-099: 提出 NB (本線 casmi26-p097-src の cell 4 だけを変える) と資産 Dataset casmi26-p099-msa を作る (push はしない)。規則 ledger `p099-impl-rule`。

Dataset (data/processed/kaggle_assets/casmi26-p099-msa、private): p099_msa.py (主プロセスの query 埋め込み)・p099_dreams.py (= src/casmi/dreams.py、
DreaMS の推論の自前の書き直し)・p099_probe_patch.py (probe_core2 の 2 段目に w·msa_z)・dreams_ssl_sd.pt (DreaMS ssl の state_dict、
Zenodo 10997887 CC BY 4.0 / HF MIT、Bushuiev et al.)・p099_heads.pt (gate 0 の head、測ったもの)・mol_head.npz (worker 用 numpy)・manifest.json (sha256)。
NB の cell 4 の変更 (他のセルは無改変、sha256 を assert):
  ① probe_core2 に p099_probe_patch.py を足す (sha256 を NB の中で assert)
  ② RUNNER の pc_lists に msa_used を足す (置換 1 回を assert)
  ③ runner の前に主プロセス (GPU) で query の埋め込みを /kaggle/working/p099_qz.npz に、env (P099_QZ・P099_HEAD・P099_W、BLAS/OMP 1 スレッド) を runner の間だけ
  ④ runner の後に健全性 (msa_used の割合 >= 0.9、qz の被覆 >= 0.9 × 0.92) を落ちる assert、digest (qz の先頭 6 成分・枠の key) を p099_digest.json と log に
usage: scripts/run_limited.sh --cores 2 .venv_gpu/bin/python scripts/p099_make_nb.py [--ds-only|--nb-only]
"""
import argparse, hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
DS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p099-msa')
NB97 = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
NB97_SHA = 'c83a4a3afdb05cda5cb750e0245657091b8195a793bfa94cc7b04425ba15b287'
OUTD = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p099-src')
W = 0.3
HEADS = ['']
COV_EXP = 0.92          # jnp_c1 (np-examples 型) の正イオン <= 1000 の spectrum を持つ分子の割合 230/250 (p099-impl-rule)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def build_ds():
    import torch
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi import dreams as dm
    os.makedirs(DS, exist_ok=True)
    m = dm.load_ssl(os.path.join(MAIN, 'external/dreams/hf/ssl_model.ckpt'))
    torch.save(m.state_dict(), os.path.join(DS, 'dreams_ssl_sd.pt'))
    for f in os.listdir(DS):        # 前の版の head を消す (平均の head に差し替えるとき)
        if f.startswith(('p099_heads', 'mol_head')):
            os.remove(os.path.join(DS, f))
    for k, t in enumerate(HEADS):
        shutil.copy(os.path.join(MAIN, f'processed/p099/heads{t}.pt'), os.path.join(DS, f'p099_heads_{k}.pt'))
        shutil.copy(os.path.join(MAIN, f'processed/p099/qz/mol_head{t}.npz'), os.path.join(DS, f'mol_head_{k}.npz'))
    for f in ('p099_msa.py', 'p099_probe_patch.py', 'p099_dreams.py'):
        shutil.copy(os.path.join(HERE, 'p099_ds', f), os.path.join(DS, f))
    assert sha(os.path.join(DS, 'p099_dreams.py')) == sha(os.path.join(ROOT, 'src/casmi/dreams.py'))
    files = sorted(f for f in os.listdir(DS) if f not in ('dataset-metadata.json', 'manifest.json'))
    man = dict(prop='PROP-099', w=W, heads=[f'heads{t}.pt' for t in HEADS], sha256={f: sha(os.path.join(DS, f)) for f in files},
               sources=dict(dreams='DreaMS ssl_model (Zenodo 10997887 CC BY 4.0 / HF roman-bushuiev/DreaMS MIT、Bushuiev et al. Nat Biotech 2025)。'
                                   'GeMS (MassIVE の GNPS) だけの自己教師あり。state_dict に書き出しただけ (重みは不変)',
                            heads='自前: train.parquet (コンペデータ) の spectrum の DreaMS 埋め込み と RDKit Morgan r2 2048 の対照学習 (scripts/p099_g0.py --stage train、PROP-099 gate 0)',
                            code='自前 (p099_dreams.py は原典 pluskal-lab/DreaMS (MIT) の推論部の書き直し)'))
    json.dump(man, open(os.path.join(DS, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(dict(title='casmi26-p099-msa', id='kanekotakafumi/casmi26-p099-msa', licenses=[dict(name='other')]),
              open(os.path.join(DS, 'dataset-metadata.json'), 'w'), indent=1)
    print('[p099 ds]', DS, {f: os.path.getsize(os.path.join(DS, f)) for f in files}, flush=True)
    return man


PRE = '''# [PROP-099 追加] PubChem 枠の 2 段目に {w}·msa_z (msa = 自前 head の DreaMS 埋め込み ↔ Morgan の cos)。資産 casmi26-p099-msa
_P099_DIR = os.path.dirname(sorted(glob.glob('/kaggle/input/**/p099_msa.py', recursive=True), key=len)[0])
_P099_SHA = {shas!r}
for _f, _h in _P099_SHA.items():
    assert hashlib.sha256(open(os.path.join(_P099_DIR, _f), 'rb').read()).hexdigest() == _h, ('p099 資産の sha256 が違う', _f)
sys.path.insert(0, _P099_DIR)
import p099_msa
_t99 = time.time()
_P099_K = {nh}
_P099_NQ, _P099_NT = p099_msa.compute_qz(os.path.join(COMP, 'test.parquet'), os.path.join(_P099_DIR, 'dreams_ssl_sd.pt'),
                                         [os.path.join(_P099_DIR, f'p099_heads_{{k}}.pt') for k in range(_P099_K)], '/kaggle/working/p099_qz.npz')
print('[p099] qz', _P099_NQ, 'of', _P099_NT, 'molecules', f'{{time.time()-_t99:.0f}}s', flush=True)
assert _P099_NQ >= 0.9 * {cov} * _P099_NT, ('p099: qz の被覆が足りない', _P099_NQ, _P099_NT)
_P099_ENV = dict(P099_QZ='/kaggle/working/p099_qz.npz', P099_HEAD=','.join(os.path.join(_P099_DIR, f'mol_head_{{k}}.npz') for k in range(_P099_K)), P099_W='{w}',
                 OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
_P099_OLD = {{k: os.environ.get(k) for k in _P099_ENV}}
os.environ.update(_P099_ENV)
'''
POST = '''# [PROP-099 追加] runner の env を戻し、健全性 (msa_used) を落ちる assert、digest を残す
for _k, _v in _P099_OLD.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v
_q99 = np.load('/kaggle/working/p099_qz.npz')
_qz99 = dict(zip([str(x) for x in _q99['molecule_id']], _q99['z']))
_pc99 = [m for m, v in PC.items() if v.get('pc') and str(m) in _qz99]
_used99 = sum(bool(PC[m].get('msa_used')) for m in _pc99)
print('[p099] msa_used', _used99, 'of', len(_pc99), '(枠があり qz のある分子) / PC', len(PC), flush=True)
assert len(PC) > 0 and len(_pc99) > 0 and _used99 >= 0.9 * len(_pc99), ('p099: msa が付いた分子が足りない', _used99, len(_pc99), len(PC))
P099_DIGEST = {{str(m): dict(qz=[round(float(x), 6) for x in _qz99[str(m)][0][:6]] if str(m) in _qz99 else None,
                            keys=list(v.get('pc_keys', [])), S=v.get('S')) for m, v in PC.items()}}
json.dump(dict(w={w}, n_qz=_P099_NQ, n_test=_P099_NT, msa_used=_used99, n_pc_qz=len(_pc99), digest=P099_DIGEST),
          open('/kaggle/working/p099_digest.json', 'w'))
print('[p099] DIGEST', json.dumps({{m: dict(qz=d['qz'], keys5=d['keys'][:5]) for m, d in sorted(P099_DIGEST.items())[:12]}}), flush=True)
print('[p099] HEALTH_OK', flush=True)
'''


def build_nb(man):
    assert sha(NB97) == NB97_SHA
    nb = json.load(open(NB97))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    hit = [i for i, c in enumerate(codes) if "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)" in src(c)]
    assert len(hit) == 1, hit
    c = codes[hit[0]]
    s = src(c)
    shas = {f: h for f, h in man['sha256'].items() if f.endswith(('.py', '.pt', '.npz'))}
    assert len([f for f in shas if f.startswith('p099_heads_')]) == len(HEADS) == len([f for f in shas if f.startswith('mol_head_')])
    reps = [
        ("open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n",
         "import glob, hashlib\nimport numpy as np\n" + PRE.format(w=W, shas=shas, cov=COV_EXP, nh=len(HEADS))
         + "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH + open(os.path.join(_P099_DIR, 'p099_probe_patch.py')).read())\n"
         + "_r99 = \"top_pop=d.get('top_pop', 0.0), **extra[mid])\"\n"
         + "assert RUNNER.count(_r99) == 1, 'p099: RUNNER の置換先が 1 つでない'\n"
         + "RUNNER = RUNNER.replace(_r99, \"top_pop=d.get('top_pop', 0.0), msa_used=bool(d.get('msa_used')), **extra[mid])\")\n"),
        ("print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')",
         "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')\n" + POST.format(w=W)),
    ]
    for old, new in reps:
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    c['source'] = s
    os.makedirs(OUTD, exist_ok=True)
    out = os.path.join(OUTD, 'casmi26-p099.ipynb')
    json.dump(nb, open(out, 'w'), ensure_ascii=False, indent=1)
    km = json.load(open(os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/kernel-metadata.json')))
    km.update(id='kanekotakafumi/casmi26-p099-src', title='casmi26-p099-src', code_file='casmi26-p099.ipynb', enable_gpu=False)
    km['dataset_sources'] = km['dataset_sources'] + ['kanekotakafumi/casmi26-p099-msa']
    json.dump(km, open(os.path.join(OUTD, 'kernel-metadata.json'), 'w'), indent=1)
    other = [sha256_cell(src(x)) for i, x in enumerate(codes) if i != hit[0]]
    base = [sha256_cell(src(x)) for i, x in enumerate([c0 for c0 in json.load(open(NB97))['cells'] if c0['cell_type'] == 'code']) if i != hit[0]]
    assert other == base, '変えたセル以外が本線と違う'
    json.dump(dict(base=NB97, base_sha256=NB97_SHA, cell_changed=hit[0], nb_sha256=sha(out), w=W, heads=HEADS, ds_sha256=shas),
              open(os.path.join(OUTD, 'nb_build.json'), 'w'), indent=1)
    print('[p099 nb]', out, 'cell', hit[0], sha(out)[:12], flush=True)


def sha256_cell(s):
    return hashlib.sha256(s.encode()).hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nb-only', action='store_true')
    ap.add_argument('--heads', default='', help="同梱する head の版 (例 _s1,_s2,_s3,_s4,_s5 = 平均の head、p099-ens-rule)。'' = gate 0 の 1 本")
    a = ap.parse_args()
    HEADS[:] = a.heads.split(',')
    man = json.load(open(os.path.join(DS, 'manifest.json'))) if a.nb_only else build_ds()
    build_nb(man)
