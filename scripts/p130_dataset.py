"""PROP-130 LB の段: Dataset casmi26-p130-c の木 (upload する木そのもの) と故障注入の木を作る (scripts/p128_dataset.py の写しで重みだけ δ_J の 8 本)。
c128・c127 の部品は casmi26-p128-c と同じ版 (sha を assert)。重みは p130-c0 (data/processed/p130/c0/models、identity.json の sha と照合)。

木 data/processed/kaggle_assets/casmi26-p130-c/casmi26-p130-c/:
  c128/{__init__,inject,nb}.py・c127/{__init__,guard}.py (src の写し、casmi26-p128-c と同じバイト) / models/delta_J_s{7..77}.txt
  (data/processed/p130/c0/models、p130-c0 の identity.json の sha と照合) / features.json (150 列・木 370・θ q50) / PROVENANCE.md / MANIFEST.json / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p130-c-fault/casmi26-p130-c/: 同じ木で models/delta_J_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: evidence experiments/evidence/p130-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p130_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
TREE = KA / 'casmi26-p130-c/casmi26-p130-c'
FAULT = KA / 'casmi26-p130-c-fault/casmi26-p130-c'
EV = WT / 'experiments/evidence/p130-smoke'
P128_TREE = KA / 'casmi26-p128-c/casmi26-p128-c'   # 部品 (c128・c127) の版をここと突き合わせる
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
INJ_SHA8 = 'b58e886c'   # p128_e1.ipynb の注入のセル (H・9 lane・J の器) と同じ版
PROV = """# casmi26-p130-c (PROP-130)

Inference parts for the "C" re-ranker variant delta ("one thick C": engine-1 features computed on every candidate of the A set) used by our
CASMI 2026 submission notebook casmi26-p130g-src (delta_J + engine-1 top-1 guard). Same code as casmi26-p128-c; only the boosters differ
(delta_J = the same 150 features, retrained on more training questions: the PROP-128 panel H plus competition-train-derived panels J).
The candidate-set table itself comes from casmi26-p125-c (c125); this dataset adds the engine-1 injection, the extra columns, the boosters and the guard.

| file | what | how it is built (code in our repository) |
|---|---|---|
| c128/inject.py | replaces the candidate window of engine 1 by the A-set candidates, all computed through the same path as generated candidates | `src/c128/inject.py` (copied verbatim) |
| c128/nb.py | attaches the engine-1 feature matrix to the candidate table (columns `e1__*`) and adds 6 molecule-wide GL/ICE/frag columns | `src/c128/nb.py` (copied verbatim) |
| c127/*.py | the guard: rank by the mean probability of 8 boosters, de-duplicate by the metric key, and move the engine-1 top candidate to rank 1 when the mean raw-score gap to the top is below theta | `src/c127/` (copied verbatim, PROP-127) |
| models/delta_J_s*.txt | 8 LightGBM boosters (text, 370 trees each, 150 features), trained by us on competition-train-derived panels only | `scripts/p130_c0.py` (re-train with `scripts/p130_fit.py` build() and train(T, feats, mono, seed, 370), rules in `experiments/evidence/p130-rule/rules.json`) |
| features.json | feature names, tree count, seeds and theta | `scripts/p130_c0.py` |

The training tables are built by `scripts/p130_s1.py`, `scripts/p130_h.py`, `scripts/p128_h.py`, `scripts/p128_table.py` (and `scripts/p120_feat.py`, `scripts/p123_*.py`) from the competition train data
(host 751373: intermediates come with the code that generates them). LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    idn = json.load(open(WT / 'experiments/evidence/p130-c0/identity.json'))
    assert all(idn[k]['pass_'] for k in ('S0', 'reload', 'agg', 'parity')), 'p130-c0 の identity が通っていない'
    msha = {int(k): v['sha256'] for k, v in idn['models'].items()}
    assert sorted(msha) == SEEDS, sorted(msha)
    assert sha(WT / 'src/c128/inject.py').startswith(INJ_SHA8), 'inject.py が H・9 lane・J の器の版と違う'
    fj = PR / 'p130/c0/features.json'
    assert sha(fj) == idn['features_json_sha256'], 'features.json が p130-c0 と違う'
    if TREE.exists():
        shutil.rmtree(TREE)
    for d in ('c128', 'c127', 'models'):
        (TREE / d).mkdir(parents=True)
    for f in ('__init__.py', 'inject.py', 'nb.py'):
        shutil.copyfile(WT / 'src/c128' / f, TREE / 'c128' / f)
    for f in ('__init__.py', 'guard.py'):
        shutil.copyfile(WT / 'src/c127' / f, TREE / 'c127' / f)
    models = {}
    for sd in SEEDS:
        f = f'delta_J_s{sd}.txt'
        src = PR / 'p130/c0/models' / f
        assert sha(src) == msha[sd], (f, 'p130-c0 の sha と違う')
        shutil.copyfile(src, TREE / 'models' / f); models[f] = msha[sd]
    for d, fs in (('c128', ('__init__.py', 'inject.py', 'nb.py')), ('c127', ('__init__.py', 'guard.py'))):
        for f in fs:   # 部品は PROP-128 の Dataset (δ+守りの LB の版) と同じバイト
            assert sha(TREE / d / f) == sha(P128_TREE / d / f), (d, f, 'casmi26-p128-c の部品と違う')
    F = json.load(open(fj)); F8 = json.load(open(P128_TREE / 'features.json'))
    assert F['feats'] == F8['feats'] and F['e1_names'] == F8['e1_names'] and F['m6'] == F8['m6'] and F['seeds'] == F8['seeds'], 'features.json の列が δ と違う'
    assert F['n_trees'] == 370 and F['theta'] == 1.8899601718792158 and F['arm'] == 'delta_J', (F['n_trees'], F['theta'], F['arm'])
    shutil.copyfile(fj, TREE / 'features.json')
    (TREE / 'PROVENANCE.md').write_text(PROV)
    sys.path.insert(0, str(WT / 'src'))
    import c127, c128
    F = json.load(open(fj))
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-130', files=files, n_files=len(files), models=models, c128_version=c128.VERSION, c127_version=c127.VERSION,
               arm=F['arm'], n_trees=F['n_trees'], n_feats=len(F['feats']), theta=F['theta'], lightgbm_venv=__import__('lightgbm').__version__)
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p130-c', id='kanekotakafumi/casmi26-p130-c', licenses=[dict(name='other')],
                   description='PROP-130: engine-1 injection code, eight LightGBM boosters (delta_J arm, trained by us on competition-train-derived data) '
                               'and the engine-1 top-1 guard code for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    if FAULT.exists():
        shutil.rmtree(FAULT)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / 'models/delta_J_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-130 S5)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), models=models,
               c128_version=c128.VERSION, c127_version=c127.VERSION, inject_sha=files['c128/inject.py'], fault_model_sha=sha(FAULT / 'models/delta_J_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 2))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p130 dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
