"""PROP-133 段 ④: Dataset の木 2 本 (casmi26-p133d-c = D_r3、casmi26-p133a-c = A′) と D の故障注入の木を作る (scripts/p130_dataset.py の型で重みだけ替える)。
c128・c127 の部品は casmi26-p130-c (δ_J+守りの LB の版) と同じバイト (assert)。重みと features.json は lb_c0.py の出力 (c0.json の sha と照合)。

木 data/processed/kaggle_assets/casmi26-p133<x>-c/casmi26-p133<x>-c/:
  c128/{__init__,inject,nb}.py・c127/{__init__,guard}.py / models/<腕>_s{7..77}.txt / features.json (150 列・木・θ q50) / PROVENANCE.md / MANIFEST.json / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p133d-c-fault/casmi26-p133d-c/: 同じ木で models/D_r3_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: experiments/evidence/p133-smoke/dataset.json (2 本の list、smoke_lib の前段が MANIFEST の sha を照合する)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p133/lb_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
EV = WT / 'experiments/evidence/p133-smoke'
C0 = WT / 'experiments/evidence/p133-c0/c0.json'
P130_TREE = KA / 'casmi26-p130-c/casmi26-p130-c'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
KIND = {'d': 'D_r3', 'a': 'A_prime'}
DESC = {'D_r3': 'D_r3 = the delta re-ranker retrained on the PROP-128 panel H plus about 9,000 extra training questions from structures held out of the '
                 'upstream models (holdout, PROP-133), with the precursor-error columns of non-timsTOF natural-product questions re-drawn from timsTOF errors',
        'A_prime': 'A_prime = the delta re-ranker retrained on the PROP-128 panel H only, through the same training code as D_r3 (the control of PROP-133)'}
PROV = """# {name} (PROP-133)

Inference parts for the "C" re-ranker of our CASMI 2026 submission notebook {kernel} ({arm} + engine-1 top-1 guard).
Same code as casmi26-p130-c (PROP-130); only the boosters, the tree count and theta differ.
{desc}.

| file | what | how it is built (code in our repository) |
|---|---|---|
| c128/inject.py | replaces the candidate window of engine 1 by the A-set candidates, all computed through the same path as generated candidates | `src/c128/inject.py` (copied verbatim) |
| c128/nb.py | attaches the engine-1 feature matrix to the candidate table (columns `e1__*`) and adds 6 molecule-wide GL/ICE/frag columns | `src/c128/nb.py` (copied verbatim) |
| c127/*.py | the guard: rank by the mean probability of 8 boosters, de-duplicate by the metric key, and move the engine-1 top candidate to rank 1 when the mean raw-score gap to the top is below theta | `src/c127/` (copied verbatim, PROP-127) |
| models/{arm}_s*.txt | 8 LightGBM boosters (text, {nt} trees each, the same 150 features as casmi26-p130-c), trained by us on competition-train-derived questions only | `scripts/p133/fit_arms.py --stage arm --arm {arm}` (rules in `experiments/evidence/p133-rule/rules.json`), copied by `scripts/p133/lb_c0.py` |
| features.json | feature names, tree count, seeds and theta (q50 of the gap on the arm's own out-of-fold H, `experiments/evidence/p133-s2/guard.json`) | `scripts/p133/lb_c0.py` |

The training tables are built by `scripts/p133/fit_arms.py --stage prep` from the PROP-134 feature tables (`scripts/p134/*`) and the PROP-133 holdout features
(`scripts/p133/feat_chain.sh`, `scripts/p133/r3_ppm.py`), all derived from the competition train data (host 751373: intermediates come with the code that generates them).
LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build(x):
    arm = KIND[x]
    name = f'casmi26-p133{x}-c'
    tree = KA / name / name
    c0 = json.load(open(C0))
    assert all(c0['pass_'].values()), c0['pass_']
    ca = c0['arms'][arm]
    src = PR / 'p133/lb/c0' / arm
    fj = src / 'features.json'
    assert sha(fj) == ca['features_json_sha256'], (arm, 'features.json が c0 と違う')
    if tree.exists():
        shutil.rmtree(tree)
    for d in ('c128', 'c127', 'models'):
        (tree / d).mkdir(parents=True)
    for d, fs in (('c128', ('__init__.py', 'inject.py', 'nb.py')), ('c127', ('__init__.py', 'guard.py'))):
        for f in fs:
            shutil.copyfile(WT / 'src' / d / f, tree / d / f)
            assert sha(tree / d / f) == sha(P130_TREE / d / f), (d, f, 'casmi26-p130-c の部品と違う')
    models = {}
    for sd in SEEDS:
        f = f'{arm}_s{sd}.txt'
        assert sha(src / 'models' / f) == ca['models'][f], (f, 'c0 の sha と違う')
        shutil.copyfile(src / 'models' / f, tree / 'models' / f); models[f] = ca['models'][f]
    F = json.load(open(fj)); F0 = json.load(open(P130_TREE / 'features.json'))
    assert F['feats'] == F0['feats'] and F['e1_names'] == F0['e1_names'] and F['m6'] == F0['m6'] and F['seeds'] == F0['seeds'] == SEEDS
    assert F['arm'] == arm and F['n_trees'] == ca['n_trees'] and F['theta'] == ca['theta'] and F['models'] == models
    shutil.copyfile(fj, tree / 'features.json')
    kernel = f'casmi26-p133{x}-src'
    (tree / 'PROVENANCE.md').write_text(PROV.format(name=name, kernel=kernel, arm=arm, desc=DESC[arm], nt=F['n_trees']))
    sys.path.insert(0, str(WT / 'src'))
    import c127, c128
    files = {str(p.relative_to(tree)): sha(p) for p in sorted(tree.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-133', files=files, n_files=len(files), models=models, c128_version=c128.VERSION, c127_version=c127.VERSION,
               arm=arm, n_trees=F['n_trees'], n_feats=len(F['feats']), theta=F['theta'], lightgbm_venv=__import__('lightgbm').__version__)
    json.dump(man, open(tree / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title=name, id=f'kanekotakafumi/{name}', licenses=[dict(name='other')],
                   description=f'PROP-133: engine-1 injection code, eight LightGBM boosters ({arm} arm, trained by us on competition-train-derived data) '
                               'and the engine-1 top-1 guard code for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(tree / 'dataset-metadata.json', 'w'), indent=1)
    out = dict(x=x, arm=arm, name=name, tree=str(tree), manifest_sha=sha(tree / 'MANIFEST.json'), n_files=len(files), models=models,
               n_trees=F['n_trees'], theta=F['theta'], c128_version=c128.VERSION, c127_version=c127.VERSION,
               size_mb=round(sum((tree / f).stat().st_size for f in files) / 1e6, 2))
    if x == 'd':
        fault = KA / f'{name}-fault' / name
        if fault.exists():
            shutil.rmtree(fault)
        shutil.copytree(tree, fault)
        with open(fault / f'models/{arm}_s7.txt', 'a') as f:
            f.write('\n# fault injection (PROP-133 S5)\n')
        out.update(fault=str(fault), fault_model_sha=sha(fault / f'models/{arm}_s7.txt'))
    return out


def main():
    res = [build('d'), build('a')]
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p133 dataset]', json.dumps([{k: r[k] for k in ('name', 'manifest_sha', 'n_trees', 'theta', 'size_mb')} for r in res]))


if __name__ == '__main__':
    main()
