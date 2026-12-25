"""PROP-129 段 4 の LB (D+守り): Dataset casmi26-p129d-c の木 (upload する木そのもの) と故障注入の木を作る (scripts/p129_dataset.py の型)。

D = 束_J (deltaLR_J: δ の 150 列 + RELX 主 10 列・lambdarank・木 201・8 seed、130 の J の学習の問い sel delta_J 3,035 で学んだ、p129-s2)。
θ = p129-s2 の guard の theta_sel 0.8506554176272814 (選ぶ半分の D3_tt′ 最大、rules2 の guard のとおり)。
木 data/processed/kaggle_assets/casmi26-p129d-c/casmi26-p129d-c/:
  c129/{__init__,relx,agg}.py (src/c129 の写し、casmi26-p129-c と同じ版) / models/deltaLR_J_s{7..77}.txt (data/processed/p129/s2/models、p129-s2 の 8 本そのもの) /
  features.json (160 列 = 重みの feature_name・木 201・θ) / PROVENANCE.md / MANIFEST.json / dataset-metadata.json
故障注入 (S5) data/processed/kaggle_assets/casmi26-p129d-c-fault/casmi26-p129d-c/: models/deltaLR_J_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
出力: experiments/evidence/p129d-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129d_dataset.py
"""
import hashlib, json, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
NAME = 'casmi26-p129d-c'
TREE = KA / NAME / NAME
FAULT = KA / f'{NAME}-fault' / NAME
EV = WT / 'experiments/evidence/p129d-smoke'
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
N_TREES = 201
ARM = 'deltaLR_J'
PROV = """# casmi26-p129d-c (PROP-129, stage 4 "D")

Inference parts for the "C" re-ranker variant "bundle_J" (delta + 10 relative columns across candidates, lambdarank objective,
trained on the extended query set of PROP-130) used by our CASMI 2026 submission notebook casmi26-p129d-src.
It runs on top of casmi26-p130-c (delta_J: engine-1 injection and guard code, and the base lists).

| file | what | how it is built (code in our repository) |
|---|---|---|
| c129/relx.py | relative columns within a molecule's candidate set (family votes, rank summaries, top-1 lead over the runner-up) | `src/c129/relx.py` (copied verbatim) |
| c129/agg.py | per-molecule standardisation of the raw scores and the mean over 8 boosters | `src/c129/agg.py` (copied verbatim) |
| models/deltaLR_J_s*.txt | 8 LightGBM boosters (text, 201 trees each, 160 features, lambdarank), trained by us on competition-train-derived panels only | `scripts/p129_s2.py --stage run` |
| features.json | feature names, tree count, seeds, objective and the guard theta | `scripts/p129d_dataset.py` |

The training table is the PROP-130 table (`scripts/p130_q.py` / `scripts/p130_fit.py`, competition train data only) re-assembled by
`scripts/p129_s2.py --stage build` with the relative columns added (host 751373: intermediates come with the code that generates them).
LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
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
    s2 = json.load(open(WT / 'experiments/evidence/p129-s2/s2.json'))
    theta = float(s2['guard']['theta_sel'])
    rules2 = json.load(open(WT / 'experiments/evidence/p129-rule2/rules.json'))
    assert theta == rules2['arms'][ARM]['theta_grid'][s2['guard']['sel_idx']] == 0.8506554176272814, theta
    assert rules2['arms'][ARM]['n_trees'] == N_TREES
    f130 = json.load(open(KA / 'casmi26-p130-c/casmi26-p130-c/features.json'))['feats']
    f128 = json.load(open(PR / 'p128/c0/features.json'))['feats']
    assert list(f130) == list(f128) and len(f128) == 150, 'δ_J の 150 列が δ と違う'
    feats = list(f130) + list(c129.R_MAIN)
    for t in (TREE, FAULT):
        if t.exists():
            shutil.rmtree(t)
    for d in ('c129', 'models'):
        (TREE / d).mkdir(parents=True)
    for f in ('__init__.py', 'relx.py', 'agg.py'):
        shutil.copyfile(WT / 'src/c129' / f, TREE / 'c129' / f)
        assert sha(WT / 'src/c129' / f) == sha(KA / 'casmi26-p129-c/casmi26-p129-c/c129' / f), (f, 'casmi26-p129-c の c129 と違う')
    models = {}
    for sd in SEEDS:
        f = f'{ARM}_s{sd}.txt'
        src = PR / 'p129/s2/models' / f
        b = lgb.Booster(model_file=str(src))
        assert b.feature_name() == feats and b.current_iteration() == N_TREES, (f, b.current_iteration(), b.feature_name()[-3:])
        assert 'objective=lambdarank' in src.read_text()[:4000], (f, 'lambdarank でない')
        shutil.copyfile(src, TREE / 'models' / f); models[f] = sha(src)
    F = dict(feats=feats, n_trees=N_TREES, seeds=SEEDS, objective='lambdarank', theta=theta, arm=ARM, relx_version=c129.VERSION,
             score='分子の中で標準化した raw の 8 seed の平均 (c129.agg.agg_scores)', source='p129-s2 (段 4 の D)')
    json.dump(F, open(TREE / 'features.json', 'w'), indent=1, ensure_ascii=False)
    (TREE / 'PROVENANCE.md').write_text(PROV)
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-129', stage='段 4 (D)', files=files, n_files=len(files), models=models, c129_version=c129.VERSION, arm=ARM,
               n_trees=N_TREES, n_feats=len(feats), theta=theta, lightgbm_venv=lgb.__version__)
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title=NAME, id=f'kanekotakafumi/{NAME}', licenses=[dict(name='other')],
                   description='PROP-129 stage 4: relative-column code and eight LightGBM lambdarank boosters (bundle_J arm, trained by us on '
                               'competition-train-derived data) for the candidate-set re-ranker C. See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / f'models/{ARM}_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-129 stage 4 S5)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), models=models,
               c129_version=c129.VERSION, theta=theta, arm=ARM, n_trees=N_TREES, fault_model_sha=sha(FAULT / f'models/{ARM}_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 2))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p129d dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
