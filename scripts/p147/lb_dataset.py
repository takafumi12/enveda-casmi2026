"""PROP-147 段 4 の後半: 提出 NB の Dataset 3 つ (腕ごと) と故障注入の木を作る。scripts/p136/lb_dataset.py の型。
  casmi26-p147b2-c  = B2_full   (kernel casmi26-p147b2-src = B2+守り、casmi26-p147b2o-src = B2 守りなし が同じ Dataset を使う)
  casmi26-p147b3n-c = B3mn_full (kernel casmi26-p147b3n-src = B3mn+守り)
  casmi26-p147b3c-c = B3mc_full (kernel casmi26-p147b3c-src = B3mc 守りなし)
各木 = 重み 8 本 + features.json (156 列 = δ_R の 155 + stk) + c128・c127 (casmi26-p136d-c と同じバイトを assert) + PROVENANCE + MANIFEST。
cell 21 が len(models) == 8 を assert するので腕ごとに分ける。「今の C + pop」の欄は casmi26-p136d-c をそのまま使う (ここでは作らない)
出力: data/processed/kaggle_assets/<名前>/<名前>/・<名前>-fault/、experiments/evidence/p147-s4/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/lb_dataset.py   (先に scripts/p147/lb_c0.py)
"""
import hashlib, json, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
EV = WT / 'experiments/evidence/p147-s4'
C0 = EV / 'c0.json'
P136_TREE = KA / 'casmi26-p136d-c/casmi26-p136d-c'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
DS = {'B2_full': ('casmi26-p147b2-c', 'casmi26-p147b2-src / casmi26-p147b2o-src'),
      'B3mn_full': ('casmi26-p147b3n-c', 'casmi26-p147b3n-src'),
      'B3mc_full': ('casmi26-p147b3c-c', 'casmi26-p147b3c-src')}
WHAT = {'B2_full': 'the PROP-136 training questions (panel H + the 241 enveda-np-examples structures) plus the natural-product C2 questions of our extra panel hx',
        'B3mn_full': 'the B2 questions plus re-drawn simulated natural-product C2 questions of our retrained engine 1 (lane rm, natural-product side)',
        'B3mc_full': 'the B3mn questions plus re-drawn simulated enveda-180 C2b and C1 questions of our retrained engine 1 (lane rm)'}
PROV = """# {name} (PROP-147)

Inference parts for the "C" re-ranker of our CASMI 2026 submission notebook(s) {kernel} ({arm}).
Same code as casmi26-p136d-c (PROP-136); the boosters, the tree count, theta and one extra column `stk` differ.
{arm} = the delta re-ranker trained on {what}, all derived from the competition train data, with the engine-1 columns computed by our own
retrained engine 1 (PROP-136: the public MIT training code of Ahmed Berat Ozer, ahmedberatozer/casmi26-training-code, re-run by us on our own inputs).
`stk` = the within-molecule rank quantile (descending, method min, divided by the number of window rows) of the raw engine-1 ranker score
of the candidate rows inside the engine-1 window; missing outside the window.

| file | what | how it is built (code in our repository) |
|---|---|---|
| c128/inject.py | replaces the candidate window of engine 1 by the A-set candidates, all computed through the same path as generated candidates | `src/c128/inject.py` (copied verbatim) |
| c128/nb.py | attaches the engine-1 feature matrix to the candidate table (columns `e1__*`) and adds 6 molecule-wide GL/ICE/frag columns | `src/c128/nb.py` (copied verbatim) |
| c127/*.py | the guard: rank by the mean probability of 8 boosters, de-duplicate by the metric key, and move the engine-1 top candidate to rank 1 when the mean raw-score gap to the top is below theta | `src/c127/` (copied verbatim, PROP-127) |
| models/{arm}_s*.txt | 8 LightGBM boosters (text, {nt} trees each, 156 features = the 155 of casmi26-p136d-c + `stk`), trained by us on competition-train-derived questions only | `scripts/p147/fit_b.py --stage final --arm {arm}`, copied by `scripts/p147/lb_c0.py` |
| features.json | feature names, tree count, seeds and theta (rule of `fit_x.theta_of` on the arm's own out-of-fold H, `experiments/evidence/p147-s4/final_theta.json`) | `scripts/p147/lb_c0.py` |

LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build(arm, c0, F0):
    name, kernel = DS[arm]
    src = PR / 'p147/lb/c0' / arm
    fj = src / 'features.json'
    assert sha(fj) == c0['features_json_sha256'], (arm, 'features.json が c0 と違う')
    tree = KA / name / name
    if tree.exists():
        shutil.rmtree(tree)
    for d in ('c128', 'c127', 'models'):
        (tree / d).mkdir(parents=True)
    for d, fs in (('c128', ('__init__.py', 'inject.py', 'nb.py')), ('c127', ('__init__.py', 'guard.py'))):
        for f in fs:
            shutil.copyfile(WT / 'src' / d / f, tree / d / f)
            assert sha(tree / d / f) == sha(P136_TREE / d / f), (d, f, 'casmi26-p136d-c の部品と違う')
    models = {}
    for sd in SEEDS:
        f = f'{arm}_s{sd}.txt'
        assert sha(src / 'models' / f) == c0['models'][f], (f, 'c0 の sha と違う')
        shutil.copyfile(src / 'models' / f, tree / 'models' / f); models[f] = c0['models'][f]
    F = json.load(open(fj))
    assert F['feats'][:155] == F0['feats'] and F['feats'][155:] == ['stk'] and F['e1_names'] == F0['e1_names']
    assert F['m6'] == F0['m6'] and F['seeds'] == F0['seeds'] == SEEDS
    assert F['arm'] == arm and F['n_trees'] == c0['n_trees'] and F['theta'] == c0['theta'] and F['models'] == models
    shutil.copyfile(fj, tree / 'features.json')
    (tree / 'PROVENANCE.md').write_text(PROV.format(name=name, kernel=kernel, arm=arm, nt=F['n_trees'], what=WHAT[arm]))
    import c127, c128
    files = {str(p.relative_to(tree)): sha(p) for p in sorted(tree.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-147', files=files, n_files=len(files), models=models, c128_version=c128.VERSION, c127_version=c127.VERSION,
               arm=arm, n_trees=F['n_trees'], n_feats=len(F['feats']), theta=F['theta'], lightgbm_venv=__import__('lightgbm').__version__)
    json.dump(man, open(tree / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title=name, id=f'kanekotakafumi/{name}', licenses=[dict(name='other')],
                   description=f'PROP-147: engine-1 injection code, eight LightGBM boosters ({arm} arm, trained by us on competition-train-derived data) '
                               'and the engine-1 top-1 guard code for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(tree / 'dataset-metadata.json', 'w'), indent=1)
    out = dict(arm=arm, name=name, kernels=kernel, tree=str(tree), manifest_sha=sha(tree / 'MANIFEST.json'), n_files=len(files), models=models,
               n_trees=F['n_trees'], theta=F['theta'], n_feats=len(F['feats']), c128_version=c128.VERSION, c127_version=c127.VERSION,
               size_mb=round(sum((tree / f).stat().st_size for f in files) / 1e6, 2))
    fault = KA / f'{name}-fault' / name
    if fault.parent.exists():
        shutil.rmtree(fault.parent)
    shutil.copytree(tree, fault)
    with open(fault / f'models/{arm}_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-147)\n')
    out.update(fault=str(fault), fault_model_sha=sha(fault / f'models/{arm}_s7.txt'))
    return out


def main():
    c0 = json.load(open(C0))
    assert all(c0['pass_'].values()), c0['pass_']
    F0 = json.load(open(P136_TREE / 'features.json'))
    sys.path.insert(0, str(WT / 'src'))
    res = [build(arm, c0['arms'][arm], F0) for arm in DS]
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1, ensure_ascii=False)
    for o in res:
        print('[p147 dataset]', json.dumps({k: o[k] for k in ('name', 'manifest_sha', 'n_trees', 'theta', 'n_feats', 'size_mb')}))


if __name__ == '__main__':
    main()
