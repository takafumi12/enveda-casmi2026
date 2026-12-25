"""PROP-143 段 2: δ の NB の Dataset casmi26-p143-c (C = NP_full@R-fz の 8 本 + 注入の器 + 守り) と故障注入の木を作る (scripts/p136/lb_dataset.py の写し、
違いは腕・木 178・θ 2.1472・置き場だけ)。以下は 136 の説明のまま:
scripts/p133/lb_dataset.build の型 (137 の lb_dataset と同じ作り)。違いは特徴が 155 列 (casmi26-p130-c の 150 列 + engine 1 の元素の頭 5 列 e1__el_*)・
木 236・θ 2.2415 だけで、c128・c127 の部品は casmi26-p130-c と同じバイト (assert)。
出力: data/processed/kaggle_assets/casmi26-p136d-c/casmi26-p136d-c/・casmi26-p136d-c-fault/、experiments/evidence/p136-smoke-d/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p143/lb_dataset.py   (先に scripts/p143/lb_c0.py)
"""
import hashlib, json, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
EV = WT / 'experiments/evidence/p143-smoke'
C0 = EV / 'c0.json'
P130_TREE = KA / 'casmi26-p130-c/casmi26-p130-c'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
ARM = 'NP_full_Rfz'
NAME, KERNEL = 'casmi26-p143-c', 'casmi26-p143-src'
PROV = """# {name} (PROP-143)

Inference parts for the "C" re-ranker of our CASMI 2026 submission notebook {kernel} ({arm} + engine-1 top-1 guard).
Same code as casmi26-p130-c (PROP-130) and casmi26-p136d-c (PROP-136); the boosters, the tree count and theta differ.
{arm} = the delta re-ranker retrained on the PROP-128 panel H plus the questions of all 241 enveda-np-examples structures of our dev panel
(competition train data), through the training code of PROP-137, with the engine-1 columns computed by our own retrained engine 1
(PROP-136: the public MIT training code of Ahmed Berat Ozer, ahmedberatozer/casmi26-training-code, re-run by us on our own inputs),
except that the 22 fingerprint-score columns (fz*, fp_*, *_x_fz, agree_*) are computed from our own earlier spectrum-to-fingerprint
predictors Q (4 networks in kanekotakafumi/casmi26-p103-own) instead of the retrained bank (PROP-143). The notebook recomputes those 22 columns
with the same formulas as the engine (the code is embedded in the notebook and fixed by sha256).

| file | what | how it is built (code in our repository) |
|---|---|---|
| c128/inject.py | replaces the candidate window of engine 1 by the A-set candidates, all computed through the same path as generated candidates | `src/c128/inject.py` (copied verbatim) |
| c128/nb.py | attaches the engine-1 feature matrix to the candidate table (columns `e1__*`) and adds 6 molecule-wide GL/ICE/frag columns | `src/c128/nb.py` (copied verbatim) |
| c127/*.py | the guard: rank by the mean probability of 8 boosters, de-duplicate by the metric key, and move the engine-1 top candidate to rank 1 when the mean raw-score gap to the top is below theta | `src/c127/` (copied verbatim, PROP-127) |
| models/{arm}_s*.txt | 8 LightGBM boosters (text, {nt} trees each, 155 features = the 150 of casmi26-p130-c + 5 engine-1 element-head columns), trained by us on competition-train-derived questions only | `scripts/p136/fit_xr.py --stage arm --arm NP_full` (P136XR_VAR=R-fz, P136XR_REG=1, P143_TAG=final), copied by `scripts/p143/lb_c0.py` |
| features.json | feature names, tree count, seeds and theta (q50 of the gap on the arm's own out-of-fold H, `experiments/evidence/p143-s1/final_theta.json`) | `scripts/p143/lb_c0.py` |

The training tables are built by `scripts/p136/fit_xr.py --stage prep` from the PROP-134/137 tables and the engine-1 columns of `scripts/p136/hinj_m.py`
(`scripts/p136/delta_tab_r.py`), all derived from the competition train data (host 751373: intermediates come with the code that generates them).
LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    c0 = json.load(open(C0))
    assert all(c0['pass_'].values()), c0['pass_']
    src = PR / 'p143/lb/c0' / ARM
    fj = src / 'features.json'
    assert sha(fj) == c0['features_json_sha256'], 'features.json が c0 と違う'
    tree = KA / NAME / NAME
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
        f = f'{ARM}_s{sd}.txt'
        assert sha(src / 'models' / f) == c0['models'][f], (f, 'c0 の sha と違う')
        shutil.copyfile(src / 'models' / f, tree / 'models' / f); models[f] = c0['models'][f]
    F = json.load(open(fj)); F0 = json.load(open(P130_TREE / 'features.json'))
    assert F['feats'][:150] == F0['feats'] and len(F['feats']) == 155 and F['e1_names'][:121] == F0['e1_names'] and len(F['e1_names']) == 126
    assert F['m6'] == F0['m6'] and F['seeds'] == F0['seeds'] == SEEDS
    assert F['arm'] == ARM and F['n_trees'] == c0['n_trees'] and F['theta'] == c0['theta'] and F['models'] == models
    shutil.copyfile(fj, tree / 'features.json')
    (tree / 'PROVENANCE.md').write_text(PROV.format(name=NAME, kernel=KERNEL, arm=ARM, nt=F['n_trees']))
    sys.path.insert(0, str(WT / 'src'))
    import c127, c128
    files = {str(p.relative_to(tree)): sha(p) for p in sorted(tree.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-143', files=files, n_files=len(files), models=models, c128_version=c128.VERSION, c127_version=c127.VERSION,
               arm=ARM, n_trees=F['n_trees'], n_feats=len(F['feats']), theta=F['theta'], lightgbm_venv=__import__('lightgbm').__version__)
    json.dump(man, open(tree / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title=NAME, id=f'kanekotakafumi/{NAME}', licenses=[dict(name='other')],
                   description=f'PROP-143: engine-1 injection code, eight LightGBM boosters ({ARM} arm, trained by us on competition-train-derived data) '
                               'and the engine-1 top-1 guard code for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(tree / 'dataset-metadata.json', 'w'), indent=1)
    out = dict(x='d', arm=ARM, name=NAME, tree=str(tree), manifest_sha=sha(tree / 'MANIFEST.json'), n_files=len(files), models=models,
               n_trees=F['n_trees'], theta=F['theta'], n_feats=len(F['feats']), c128_version=c128.VERSION, c127_version=c127.VERSION,
               size_mb=round(sum((tree / f).stat().st_size for f in files) / 1e6, 2))
    fault = KA / f'{NAME}-fault' / NAME
    if fault.parent.exists():
        shutil.rmtree(fault.parent)
    shutil.copytree(tree, fault)
    with open(fault / f'models/{ARM}_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-143)\n')
    out.update(fault=str(fault), fault_model_sha=sha(fault / f'models/{ARM}_s7.txt'))
    json.dump([out], open(EV / 'dataset.json', 'w'), indent=1)
    print('[p143 dataset]', json.dumps({k: out[k] for k in ('name', 'manifest_sha', 'n_trees', 'theta', 'n_feats', 'size_mb')}))


if __name__ == '__main__':
    main()
