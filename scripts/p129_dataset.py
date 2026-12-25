"""PROP-129 段 3: Dataset casmi26-p129-c の木 (upload する木そのもの) と故障注入の木を作る (scripts/p128_dataset.py の型)。

木 data/processed/kaggle_assets/casmi26-p129-c/casmi26-p129-c/:
  c129/{__init__,relx,agg}.py (src/c129 の写し) / models/deltaLR_s{7..77}.txt (data/processed/p129/models、p129-s1 の 8 本そのもの) /
  features.json (160 列 = 重みの feature_name・木 175・θ = submission-p129-rule) / PROVENANCE.md / MANIFEST.json / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p129-c-fault/casmi26-p129-c/: models/deltaLR_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: evidence experiments/evidence/p129-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
TREE = KA / 'casmi26-p129-c/casmi26-p129-c'
FAULT = KA / 'casmi26-p129-c-fault/casmi26-p129-c'
EV = WT / 'experiments/evidence/p129-smoke'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
PROV = """# casmi26-p129-c (PROP-129)

Inference parts for the "C" re-ranker variant "bundle" (delta + 10 relative columns across candidates, trained with a lambdarank objective)
used by our CASMI 2026 submission notebook casmi26-p129-src. It runs on top of casmi26-p128-c (delta: engine-1 injection and guard code).

| file | what | how it is built (code in our repository) |
|---|---|---|
| c129/relx.py | relative columns within a molecule's candidate set (family votes, rank summaries, top-1 lead over the runner-up) | `src/c129/relx.py` (copied verbatim) |
| c129/agg.py | per-molecule standardisation of the raw scores and the mean over 8 boosters | `src/c129/agg.py` (copied verbatim) |
| models/deltaLR_s*.txt | 8 LightGBM boosters (text, 175 trees each, 160 features, lambdarank), trained by us on competition-train-derived panels only | `scripts/p129_fit.py --stage run` |
| features.json | feature names, tree count, seeds, objective and the guard theta | `scripts/p129_dataset.py` |

The training tables are built by `scripts/p129_fit.py --stage feat` on top of `scripts/p128_h.py` / `scripts/p128_table.py` from the competition train data
(host 751373: intermediates come with the code that generates them). LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    sys.path.insert(0, str(WT / 'src'))
    import c129
    import lightgbm as lgb
    rule = json.load(open(WT / 'experiments/evidence/submission-p129-rule/rule.json'))
    theta = rule['arm']['guard']['theta']
    f128 = json.load(open(PR / 'p128/c0/features.json'))['feats']
    feats = list(f128) + list(c129.R_MAIN)
    if TREE.exists():
        shutil.rmtree(TREE)
    for d in ('c129', 'models'):
        (TREE / d).mkdir(parents=True)
    for f in ('__init__.py', 'relx.py', 'agg.py'):
        shutil.copyfile(WT / 'src/c129' / f, TREE / 'c129' / f)
    models = {}
    for sd in SEEDS:
        f = f'deltaLR_s{sd}.txt'
        src = PR / 'p129/models' / f
        b = lgb.Booster(model_file=str(src))
        assert b.feature_name() == feats and b.current_iteration() == 175, (f, b.current_iteration(), b.feature_name()[-3:])
        assert "objective=lambdarank" in src.read_text()[:4000], (f, 'lambdarank でない')
        shutil.copyfile(src, TREE / 'models' / f); models[f] = sha(src)
    F = dict(feats=feats, n_trees=175, seeds=SEEDS, objective='lambdarank', theta=theta, arm='deltaLR', relx_version=c129.VERSION,
             score='分子の中で標準化した raw の 8 seed の平均 (c129.agg.agg_scores)')
    json.dump(F, open(TREE / 'features.json', 'w'), indent=1, ensure_ascii=False)
    (TREE / 'PROVENANCE.md').write_text(PROV)
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-129', files=files, n_files=len(files), models=models, c129_version=c129.VERSION, arm='deltaLR', n_trees=175,
               n_feats=len(feats), theta=theta, lightgbm_venv=lgb.__version__)
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p129-c', id='kanekotakafumi/casmi26-p129-c', licenses=[dict(name='other')],
                   description='PROP-129: relative-column code and eight LightGBM lambdarank boosters (bundle arm, trained by us on '
                               'competition-train-derived data) for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    if FAULT.exists():
        shutil.rmtree(FAULT)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / 'models/deltaLR_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-129 S5)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), models=models,
               c129_version=c129.VERSION, theta=theta, fault_model_sha=sha(FAULT / 'models/deltaLR_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 2))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p129 dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
