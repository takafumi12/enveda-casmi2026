"""PROP-125 段 2: Dataset casmi26-p125-c の木 (upload する木そのもの) と故障注入の木を作る。

木 data/processed/kaggle_assets/casmi26-p125-c/casmi26-p125-c/:
  c125/{__init__,feat,nbio}.py (scripts/c125 の写し) / models/{bp_allow,c_rel}_s{7..77}.txt (data/processed/p125/c0/models、S0 の sha と照合) /
  PROVENANCE.md / MANIFEST.json (files の sha256・n_files・models・c125_version) / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p125-c-fault/casmi26-p125-c/: 同じ木で models/bp_allow_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: evidence experiments/evidence/p125-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
TREE = KA / 'casmi26-p125-c/casmi26-p125-c'
FAULT = KA / 'casmi26-p125-c-fault/casmi26-p125-c'
EV = WT / 'experiments/evidence/p125-smoke'
PROV = """# casmi26-p125-c (PROP-125)

Inference parts for the "C" re-ranker over the candidate set A, used by our CASMI 2026 submission notebooks (casmi26-p125b-src, casmi26-p125d-src).

| file | what | how it is built (code in our repository) |
|---|---|---|
| c125/*.py | feature construction (same-formula z of forward-model scores, window/PubChem path features, within-molecule relative features), score averaging, list ordering | `scripts/c125/` (copied verbatim; formulas copied from `scripts/p120_feat.py`, `scripts/p123_fit.py`, `scripts/p120_fit.py`) |
| models/bp_allow_s*.txt | 8 LightGBM boosters (text, 195 trees each), trained by us on competition-train-derived panels only | `scripts/p125_c0.py --stage s0` (re-train with `scripts/p122_fit.py` functions, same seeds, tree counts and training queries) |
| models/c_rel_s*.txt | 8 LightGBM boosters (text, 175 trees each), trained by us on competition-train-derived panels only | `scripts/p125_c0.py --stage s0` (re-train with `scripts/p123_fit.py` functions) |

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
    s0 = json.load(open(WT / 'experiments/evidence/p125-c0/s0.json'))
    assert s0['S0_pass'], 'S0 が通っていない'
    if TREE.exists():
        shutil.rmtree(TREE)
    (TREE / 'c125').mkdir(parents=True); (TREE / 'models').mkdir()
    for f in ('__init__.py', 'feat.py', 'nbio.py'):
        shutil.copyfile(WT / 'scripts/c125' / f, TREE / 'c125' / f)
    models = {}
    for f, h in sorted(s0['models'].items()):
        src = PR / 'p125/c0/models' / f
        assert sha(src) == h, (f, 'S0 の sha と違う')
        shutil.copyfile(src, TREE / 'models' / f); models[f] = h
    assert len(models) == 16, len(models)
    (TREE / 'PROVENANCE.md').write_text(PROV)
    sys.path.insert(0, str(WT / 'scripts'))
    import c125
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-125', files=files, n_files=len(files), models=models, c125_version=c125.VERSION, lightgbm_trained=s0.get('lightgbm'))
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p125-c', id='kanekotakafumi/casmi26-p125-c', licenses=[dict(name='other')],
                   description='PROP-125: inference parts of the candidate-set re-ranker C (feature code and sixteen LightGBM boosters trained by us '
                               'on competition-train-derived data). See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    if FAULT.exists():
        shutil.rmtree(FAULT)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / 'models/bp_allow_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-125 S5)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), models=models,
               c125_version=c125.VERSION, fault_model_sha=sha(FAULT / 'models/bp_allow_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 1))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p125 dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
