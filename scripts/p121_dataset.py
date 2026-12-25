"""PROP-121 段 2: Dataset casmi26-p121-a の木 (upload する木そのもの) と故障注入の木を作る。

木 data/processed/kaggle_assets/casmi26-p121-a/casmi26-p121-a/:
  a121/{__init__,feat,head,alpha,nb}.py (scripts/a121 の写し) / head/head_s{7,17,27,37}.txt (data/processed/p121/head、N0b) /
  e2_nontrain.parquet (data/processed/p121/e2_nontrain.parquet、scripts/p121_a.py make_e2_nontrain) / PROVENANCE.md /
  MANIFEST.json (files の sha256・n_files・heads・a121_version・n_B_median_band) / dataset-metadata.json
故障注入 (N4) data/processed/kaggle_assets/casmi26-p121-a-fault/casmi26-p121-a/: 同じ木で head/head_s7.txt の末尾に 1 行足す (MANIFEST は元のまま)
n_B_median_band = A′ 9 lane の分子ごとの n_B の中央値の [最小 × 0.5, 最大 × 1.5] (hidden だけ assert)。
出力: evidence experiments/evidence/p121-smoke/dataset.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p121_dataset.py
"""
import hashlib, json, os, shutil
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
KA = PR / 'kaggle_assets'
TREE = KA / 'casmi26-p121-a/casmi26-p121-a'
FAULT = KA / 'casmi26-p121-a-fault/casmi26-p121-a'
EV = WT / 'experiments/evidence/p121-smoke'
LANES = ('e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'jnp_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2')
PROV = """# casmi26-p121-a (PROP-121)

Inference parts for the "A" candidate-set head used by our CASMI 2026 submission notebook (casmi26-p121-src).

| file | what | how it is built (code in our repository) |
|---|---|---|
| a121/*.py | feature extraction (candidate window features), head scoring, list transform | `scripts/a121/` (copied verbatim) |
| head/head_s{7,17,27,37}.txt | four LightGBM boosters (text), trained by us on competition-train-derived panels only | `scripts/p121_head.py` (re-train with `scripts/p118_score.py` functions, same seeds and tree counts) |
| e2_nontrain.parquet | metric key / SMILES / mass of the non-train part of our candidate structure table (COCONUT, ChEBI/LIPID MAPS, PubChemLite parts already shipped in casmi26-p103-assets) | `scripts/p121_a.py` `make_e2_nontrain` (from `scripts/p116_r0.py` e2 table) |

LightGBM is MIT-licensed. No NIST data. sha256 of every file is in MANIFEST.json and is checked by the notebook.
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    n0b = json.load(open(WT / 'experiments/evidence/p121-a0/n0b.json'))
    assert n0b['N0b_pass']
    meds = {l: json.load(open(PR / f'p121/a0/A/{l}_meta.json'))['n_B_median'] for l in LANES}
    band = [round(min(meds.values()) * 0.5, 1), round(max(meds.values()) * 1.5, 1)]
    if TREE.exists():
        shutil.rmtree(TREE)
    (TREE / 'a121').mkdir(parents=True); (TREE / 'head').mkdir()
    for f in ('__init__.py', 'feat.py', 'head.py', 'alpha.py', 'nb.py'):
        shutil.copyfile(WT / 'scripts/a121' / f, TREE / 'a121' / f)
    heads = {}
    for sd, m in n0b['models'].items():
        src = PR / m['file']
        assert sha(src) == m['sha256'], (sd, src)
        shutil.copyfile(src, TREE / 'head' / f'head_s{sd}.txt'); heads[sd] = m['sha256']
    shutil.copyfile(PR / 'p121/e2_nontrain.parquet', TREE / 'e2_nontrain.parquet')
    (TREE / 'PROVENANCE.md').write_text(PROV)
    import sys
    sys.path.insert(0, str(WT / 'scripts'))
    import a121
    files = {str(p.relative_to(TREE)): sha(p) for p in sorted(TREE.rglob('*')) if p.is_file()}
    assert not any('__pycache__' in f for f in files), files
    man = dict(prop='PROP-121', files=files, n_files=len(files), heads=heads, a121_version=a121.VERSION, n_B_median_band=band,
               n_B_median_by_lane=meds)
    json.dump(man, open(TREE / 'MANIFEST.json', 'w'), indent=1)
    json.dump(dict(title='casmi26-p121-a', id='kanekotakafumi/casmi26-p121-a', licenses=[dict(name='other')],
                   description='PROP-121: inference parts of the candidate-set head A (feature code, four LightGBM boosters trained by us on '
                               'competition-train-derived data, non-train structure key table). See PROVENANCE.md and MANIFEST.json.'),
              open(TREE / 'dataset-metadata.json', 'w'), indent=1)
    if FAULT.exists():
        shutil.rmtree(FAULT)
    shutil.copytree(TREE, FAULT)
    with open(FAULT / 'head/head_s7.txt', 'a') as f:
        f.write('\n# fault injection (PROP-121 N4)\n')
    res = dict(tree=str(TREE), fault=str(FAULT), manifest_sha=sha(TREE / 'MANIFEST.json'), n_files=len(files), heads=heads,
               n_B_median_band=band, n_B_median_by_lane=meds, fault_head_s7_sha=sha(FAULT / 'head/head_s7.txt'),
               size_mb=round(sum((TREE / f).stat().st_size for f in files) / 1e6, 1))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'dataset.json', 'w'), indent=1)
    print('[p121 dataset]', json.dumps(res))


if __name__ == '__main__':
    main()
