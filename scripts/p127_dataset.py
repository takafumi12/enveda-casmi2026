"""PROP-127 段 2: Dataset casmi26-p127-c の木 (upload する木そのもの) と故障注入の木を作る (scripts/p125_dataset.py の型)。

木 data/processed/kaggle_assets/casmi26-p127-c/casmi26-p127-c/:
  c127/{__init__,guard}.py (src/c127 の写し) / models/b2_abs_s{7..77}.txt (data/processed/p127/c0/models、p127-c0 の identity.json の sha と照合) /
  PROVENANCE.md / MANIFEST.json (files の sha256・n_files・models・c127_version) / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p127-c-fault/casmi26-p127-c/: 同じ木で models/b2_abs_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: evidence experiments/evidence/p127-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p127_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
TREE = KA / 'casmi26-p127-c/casmi26-p127-c'
FAULT = KA / 'casmi26-p127-c-fault/casmi26-p127-c'
EV = WT / 'experiments/evidence/p127-smoke'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
PROV = """# casmi26-p127-c (PROP-127)

Inference parts for the "C" re-ranker variant beta''_abs plus the engine-1 top-1 guard, used by our CASMI 2026 submission notebook (casmi26-p127-src).
The candidate-set features themselves come from casmi26-p125-c (c125); this dataset only adds the boosters and the guard.

| file | what | how it is built (code in our repository) |
|---|---|---|
| c127/*.py | the guard: rank by the mean probability of 8 boosters, de-duplicate by the metric key, and move the engine-1 top candidate to rank 1 when the mean raw-score gap to the top is below theta = 1 | `src/c127/` (copied verbatim) |
| models/b2_abs_s*.txt | 8 LightGBM boosters (text, 193 trees each, 28 features), trained by us on competition-train-derived panels only | `scripts/p127_c0.py` stage a (re-train with `scripts/p123_fit.py` train(T, F_ABS, seed, 193), same seeds and training queries) |

The training tables are built by `scripts/p120_feat.py`, `scripts/p122_*.py`, `scripts/p123_*.py` from the competition train data (host 751373: intermediates come with the code that generates them).
LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    idn = json.load(open(WT / 'experiments/evidence/p127-c0/identity.json'))
    msha = {int(k): v['sha256'] for k, v in idn['models'].items()}
    assert sorted(msha) == SEEDS, sorted(msha)
    if TREE.exists():
        shutil.rmtree(TREE)
    (TREE / 'c127').mkdir(parents=True); (TREE / 'models').mkdir()
    for f in ('__init__.py', 'guard.py'):
        shutil.copyfile(WT / 'src/c127' / f, TREE / 'c127' / f)
    models = {}
    for sd in SEEDS:
        f = f'b2_abs_s{sd}.txt'
        src = PR / 'p127/c0/models' / f
        assert sha(src) == msha[sd], (f, 'p127-c0 の sha と違う')
        shutil.copyfile(src, TREE / 'models' / f); models[f] = msha[sd]
    (TREE / 'PROVENANCE.md').write_text(PROV)
    sys.path.insert(0, str(WT / 'src'))
    import c127
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-127', files=files, n_files=len(files), models=models, c127_version=c127.VERSION, arm='b2_abs', n_trees=193,
               lightgbm_venv=__import__('lightgbm').__version__)
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p127-c', id='kanekotakafumi/casmi26-p127-c', licenses=[dict(name='other')],
                   description='PROP-127: eight LightGBM boosters (beta-double-prime abs arm, trained by us on competition-train-derived data) '
                               'and the engine-1 top-1 guard code for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    if FAULT.exists():
        shutil.rmtree(FAULT)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / 'models/b2_abs_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-127 S5)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), models=models,
               c127_version=c127.VERSION, fault_model_sha=sha(FAULT / 'models/b2_abs_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 2))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p127 dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
