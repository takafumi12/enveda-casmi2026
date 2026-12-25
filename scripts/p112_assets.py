"""PROP-112 段 2b: δ′ v5 の入力 Dataset `casmi26-p103-assets` の version 3 を実体で作る (upload は別、scripts/p112_upload.sh)。

作り方: version 2 の木 (data/processed/kaggle_assets/casmi26-p104c-assets/casmi26-p103-assets、PROP-104) を hardlink で写し、次の 3 本だけ書き直す:
  PROVENANCE.md        : experiments/evidence/p112-smoke/PROVENANCE.md (scripts/p112_provenance.py で v2 の物から書き換え)
  MANIFEST.json        : 新しい木で sha256 を計算し直す (NB はこの 2 本を読まない: cell 3 は v4b の MANIFEST、cell 11 は MANIFEST_p026 の写し)
  dataset-metadata.json: description に version 3 の 1 文
NB が照合する MANIFEST (casmi26-v4b-models/MANIFEST.json・MANIFEST_p026.json・MANIFEST_p071.json) は v2 と同じバイト列であることを assert。
出力: data/processed/kaggle_assets/casmi26-p112-assets/casmi26-p103-assets/、evidence experiments/evidence/p112-smoke/assets.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p112_assets.py
"""
import hashlib, json, os, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KA = MAIN / 'processed/kaggle_assets'
SRC = KA / 'casmi26-p104c-assets/casmi26-p103-assets'
OUT = KA / 'casmi26-p112-assets/casmi26-p103-assets'
EV = WT / 'experiments/evidence/p112-smoke'
PROV = EV / 'PROVENANCE.md'
REWRITE = ('PROVENANCE.md', 'MANIFEST.json', 'dataset-metadata.json')
NB_CHECKED = ('casmi26-v4b-models/MANIFEST.json', 'MANIFEST_p026.json', 'MANIFEST_p071.json')
DESC_ADD = (' Version 3 (PROP-112): PROVENANCE.md updated (Kaggle versions and sha256 of third-party inputs, fp-models-v2 '
            'training code and inputs, MultiMS2 for the engine-1 ranker in casmi26-p103-own version 2). No data file changed.')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    man0 = json.load(open(SRC / 'MANIFEST.json'))
    assert PROV.is_file() and PROV.stat().st_size > 1000, PROV
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    files = sorted(str(p.relative_to(SRC)) for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert not [f for f in files if (SRC / f).is_symlink()]
    n_link = 0
    for f in files:
        if f in REWRITE:
            continue
        d = OUT / f
        d.parent.mkdir(parents=True, exist_ok=True)
        os.link(SRC / f, d)
        n_link += 1
    shutil.copyfile(PROV, OUT / 'PROVENANCE.md')
    new = sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p.relative_to(OUT).as_posix() not in ('MANIFEST.json', 'dataset-metadata.json'))
    assert set(new) == set(man0['sha256']), set(new) ^ set(man0['sha256'])
    with ThreadPoolExecutor(8) as ex:
        hs = dict(zip(new, ex.map(lambda f: sha(OUT / f), new)))
    changed = sorted(f for f in new if hs[f] != man0['sha256'][f])
    assert changed == ['PROVENANCE.md'], changed   # データの file は v2 と同じバイト列
    for f in NB_CHECKED:
        assert hs[f] == man0['sha256'][f], f
    src = dict(man0['source'])
    src['PROVENANCE.md'] = 'PROP-112 rewrite (scripts/p112_provenance.py → scripts/p112_assets.py)'
    man = dict(man0, prop='PROP-112 version 3 (PROVENANCE.md updated; data files identical to version 2)',
               base_version_manifest_sha=sha(SRC / 'MANIFEST.json'), sha256=hs, source=src)
    json.dump(man, open(OUT / 'MANIFEST.json', 'w'), indent=1)
    dm = json.load(open(SRC / 'dataset-metadata.json'))
    assert dm['id'] == 'kanekotakafumi/casmi26-p103-assets', dm
    if DESC_ADD not in dm['description']:
        dm['description'] += DESC_ADD
    json.dump(dm, open(OUT / 'dataset-metadata.json', 'w'), indent=1)
    res = dict(out=str(OUT), n_files=len(new) + 2, n_hardlinked=n_link, changed_vs_v2=changed, provenance_sha=hs['PROVENANCE.md'],
               manifest_sha=sha(OUT / 'MANIFEST.json'), v2_manifest_sha=man['base_version_manifest_sha'],
               nb_checked_unchanged={f: hs[f] for f in NB_CHECKED}, bytes=sum((OUT / f).stat().st_size for f in new))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'assets.json', 'w'), indent=1, ensure_ascii=False)
    print('[p112 assets]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
