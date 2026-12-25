"""PROP-112 段 2a: δ′ v5 の入力 Dataset `casmi26-p103-own` の新しい版を実体で作る (upload は別、scripts/p112_upload.sh)。

作り方: 段 0 の私的な写し data/processed/p112/own_9c (ranker = 9c′ 87fcb3e3、他は v4 の own の hardlink) を hardlink で写し、次の 3 本を書き直す:
  LICENSE-NOTICE.txt   : 「All other files ... from the competition train data」を直す (ranker は train + MultiMS2 (CC0) の spectrum を学習行に使用、R6)
  dataset-metadata.json: description に version 2 の 1 文
  MANIFEST.json        : 新しい木で sha256 を計算し直す (NB cell 9 が MANIFEST の sha と ranker の sha を照合する)
出力: data/processed/kaggle_assets/casmi26-p112-own/casmi26-p103-own/ (Kaggle の slug は同じ casmi26-p103-own の新しい版)、
      evidence experiments/evidence/p112-smoke/own.json (sha 一覧)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p112_own.py
"""
import hashlib, json, os, shutil
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
SRC = MAIN / 'processed/p112/own_9c'
V4 = MAIN / 'processed/kaggle_assets/casmi26-p103-own'
OUT = MAIN / 'processed/kaggle_assets/casmi26-p112-own/casmi26-p103-own'
EV = WT / 'experiments/evidence/p112-smoke'
RKN = 'p103_p2nodv_s11.pkl'
SHA_9C = '87fcb3e39e7d6585854e75cb629f4623ddd889d38e190d5b030b35d96c78ee4f'
REWRITE = ('LICENSE-NOTICE.txt', 'dataset-metadata.json', 'MANIFEST.json')
OLD_LINE = 'All other files were trained / built by us from the competition train data and our own candidate pool, with our own code.\n'
NEW_LINES = (
    'p103_p2nodv_s11.pkl (engine-1 LightGBM ranker, PROP-112) was trained by us with our own code on rows built from the competition '
    'train data plus MultiMS2 spectra (CC0-1.0): MultiMS2 spectral library, Povoa Correia, Rutz, Zamboni (ETH Zurich IMSB), '
    'Zenodo 10.5281/zenodo.17250693 (v2.0.0, 2025-10-02, CC0-1.0; GigaScience doi:10.1093/gigascience/giag069). We obtained the '
    'spectra through the Kaggle Dataset sergiomalv/casmi-open-msms-spectra (public_spectra.parquet, sha256 '
    '11b2cb81...e131, rows with source == multims2, the B half of our split mm2_split_v1). The ranker contains no spectra; '
    'the CC0 dedication places no conditions on this use.\n'
    'All other files were trained / built by us from the competition train data and our own candidate pool, with our own code.\n')
DESC_ADD = (' Version 2 (PROP-112): the engine-1 ranker p103_p2nodv_s11.pkl is replaced by one trained on competition train rows plus '
            'MultiMS2 spectra (CC0-1.0, Zenodo 10.5281/zenodo.17250693); see LICENSE-NOTICE.txt.')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    man0 = json.load(open(SRC / 'MANIFEST.json'))
    assert sha(SRC / RKN) == SHA_9C, '9c′ の sha が違う'
    assert man0['sha256'][RKN] == SHA_9C
    lic = (V4 / 'LICENSE-NOTICE.txt').read_text()
    assert lic.count(OLD_LINE) == 1, 'LICENSE-NOTICE の置換元が無い'
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    files = sorted(man0['sha256'])
    n_link = 0
    for f in files:
        if f in REWRITE:
            continue
        d = OUT / f
        d.parent.mkdir(parents=True, exist_ok=True)
        os.link(os.path.realpath(SRC / f), d)
        n_link += 1
    (OUT / 'LICENSE-NOTICE.txt').write_text(lic.replace(OLD_LINE, NEW_LINES))
    dm = json.load(open(V4 / 'dataset-metadata.json'))
    assert dm['id'] == 'kanekotakafumi/casmi26-p103-own', dm
    dm['description'] += DESC_ADD
    json.dump(dm, open(OUT / 'dataset-metadata.json', 'w'), indent=1)
    new = sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p.name not in ('MANIFEST.json', 'dataset-metadata.json'))
    assert set(new) == set(files) - {'MANIFEST.json', 'dataset-metadata.json'}, set(new) ^ set(files)
    hs = {f: sha(OUT / f) for f in new}
    for f in new:   # hardlink の写しは元と同じバイト列
        if f != 'LICENSE-NOTICE.txt':
            assert hs[f] == man0['sha256'][f], f
    v4man = json.load(open(V4 / 'MANIFEST.json'))
    diff_v4 = sorted(f for f in new if hs[f] != v4man['sha256'].get(f))
    assert diff_v4 == ['LICENSE-NOTICE.txt', RKN], diff_v4   # v4 との差は ranker と LICENSE-NOTICE だけ
    src = dict(man0['source'])
    src[RKN] = ('9c-prime ranker (PROP-112): boosters retrained by scripts/p112_train9c.py (competition train rows + MultiMS2-B rows '
                'with mass_ppm aligned), wrapped by scripts/p112_harm.py --stage wrap')
    src['LICENSE-NOTICE.txt'] = 'PROP-112 rewrite (scripts/p112_own.py)'
    man = dict(dataset=man0['dataset'], prop='PROP-103 stage 3 own assets; PROP-112 version 2 (ranker 9c-prime, LICENSE-NOTICE with MultiMS2)',
               base_version_manifest_sha=sha(V4 / 'MANIFEST.json'), sha256=hs, source={f: src.get(f) for f in new})
    json.dump(man, open(OUT / 'MANIFEST.json', 'w'), indent=1)
    res = dict(out=str(OUT), n_files=len(new) + 2, n_hardlinked=n_link, ranker_sha=hs[RKN], manifest_sha=sha(OUT / 'MANIFEST.json'),
               license_notice_sha=hs['LICENSE-NOTICE.txt'], diff_vs_v4=diff_v4, v4_manifest_sha=man['base_version_manifest_sha'],
               bytes=sum((OUT / f).stat().st_size for f in new), sha256=hs)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'own.json', 'w'), indent=1, ensure_ascii=False)
    print('[p112 own]', json.dumps({k: v for k, v in res.items() if k != 'sha256'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
