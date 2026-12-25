"""PROP-104 段 2 (c1027-C、規約の整え): δ′4 の入力 Dataset casmi26-p103-assets の新しい版を実体で作る (upload は別)。

読まない第三者の重み 9 本を物理的に外す (採点の経路では読まない = δ′4 の LOADED で 0 件。cell 1 の v4b MANIFEST の sha 照合・
cell 1 の find(ranker_0.pkl)・cell 6 の MANIFEST_p026 の照合・枠の runner の glob(fpnet_*.pt) だけが触っていた、設計レビュー B4):
  casmi26-fpnet-full1/fpnet_full1.pt
  casmi26-v3-models/{fpnet_0.pt, fpnet_1.pt, ranker_0.pkl}
  casmi26-v4b-models/{fpnet_0.pt, fe_A.pt, fe_B.pt, fe_D.pt, ranker_v4b.pkl}
作り方: 元の版 (data/processed/kaggle_assets/casmi26-p103-assets) の file を hardlink で写し、9 本は写さない。次の 4 本は書き直す:
  casmi26-v4b-models/MANIFEST.json : files から 5 本を消し、fe_models・ranker の欄を p104_note に替える (NB cell 1 の照合は files を全部見る)
  MANIFEST_p026.json・MANIFEST_p071.json : files から 9 本を消し p104_note を足す (MANIFEST_p026 は 190 → 181 本、NB cell 11 は旧 BIO の 3 本を除いた 178 本を照合)
  MANIFEST.json (この Dataset の sha256・元の path): 新しい木で計算し直す
  PROVENANCE.md : experiments/evidence/p104-s2/PROVENANCE.md (外部の原典の版・ダウンロード日と中間ファイルを作るコードの対応表、手で書いて確かめた物) を置く (無ければ止める)。
  --provenance-only: 作った木に PROVENANCE.md を足し MANIFEST.json だけ作り直す
出力: data/processed/kaggle_assets/casmi26-p104c-assets/casmi26-p103-assets/ (Kaggle の slug は同じ casmi26-p103-assets の新しい版)、
      evidence experiments/evidence/p104-s2/assets_c.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p104_c_assets.py [--no-provenance]
"""
import argparse, hashlib, json, os, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KA = MAIN / 'processed/kaggle_assets'
SRC = KA / 'casmi26-p103-assets'
OUT = KA / 'casmi26-p104c-assets/casmi26-p103-assets'
EV = WT / 'experiments/evidence/p104-s2'
PROV = EV / 'PROVENANCE.md'
REMOVED = ('casmi26-fpnet-full1/fpnet_full1.pt',
           'casmi26-v3-models/fpnet_0.pt', 'casmi26-v3-models/fpnet_1.pt', 'casmi26-v3-models/ranker_0.pkl',
           'casmi26-v4b-models/fpnet_0.pt', 'casmi26-v4b-models/fe_A.pt', 'casmi26-v4b-models/fe_B.pt',
           'casmi26-v4b-models/fe_D.pt', 'casmi26-v4b-models/ranker_v4b.pkl')
REWRITE = ('casmi26-v4b-models/MANIFEST.json', 'MANIFEST_p026.json', 'MANIFEST_p071.json', 'MANIFEST.json', 'PROVENANCE.md')
NOTE = ('PROP-104 c1027-C (2026-10-27): 9 third-party weight files that the delta-prime submission never loads as models were '
        'physically removed from this dataset version (they were only touched by sha256 integrity checks): ' + ', '.join(REMOVED))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-provenance', action='store_true', help='PROVENANCE.md を置かずに作る (smoke の先行用。upload の前に必ず作り直す)')
    ap.add_argument('--provenance-only', action='store_true',
                    help='作った木に PROVENANCE.md を足し MANIFEST.json だけ作り直す (NB はこの 2 本を読まないので smoke の走行中でも可)')
    a = ap.parse_args()
    assert (SRC / 'MANIFEST.json').is_file(), SRC
    man0 = json.load(open(SRC / 'MANIFEST.json'))
    for r in REMOVED:
        assert (SRC / r).is_file() and r in man0['sha256'], ('外す file が元の版に無い', r)
    if a.provenance_only:
        assert (OUT / 'casmi26-v4b-models/MANIFEST.json').is_file(), ('先に木を作る', OUT)
    elif OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    # __pycache__ は手元の smoke が元の木に書いた物 (upload した v1 の一覧 files_casmi26-p103-assets.txt に無い) → 写さない
    files = sorted(str(p.relative_to(SRC)) for p in SRC.rglob('*') if (p.is_file() or p.is_symlink()) and '__pycache__' not in p.parts)
    assert not [f for f in files if (SRC / f).is_symlink()], '元の版に symlink がある'
    n_link = 0
    for f in files:
        if f in REMOVED or f in REWRITE or a.provenance_only:
            continue
        d = OUT / f
        d.parent.mkdir(parents=True, exist_ok=True)
        os.link(SRC / f, d)
        n_link += 1
    # v4b MANIFEST (NB cell 1 が files を全部 sha で照合する)
    v4 = json.load(open(SRC / 'casmi26-v4b-models/MANIFEST.json'))
    rm4 = [r.split('/', 1)[1] for r in REMOVED if r.startswith('casmi26-v4b-models/')]
    n_link = n_link if not a.provenance_only else json.load(open(EV / 'assets_c.json'))['n_hardlinked']
    assert all(r in v4['files'] for r in rm4), rm4
    v4['files'] = {k: v for k, v in v4['files'].items() if k not in rm4}
    v4['p104_removed'] = dict(fe_models=v4.pop('fe_models'), ranker=v4.pop('ranker'), files=rm4)
    v4['p104_note'] = NOTE
    if not a.provenance_only:
        json.dump(v4, open(OUT / 'casmi26-v4b-models/MANIFEST.json', 'w'), indent=1)
    # MANIFEST_p026 / p071 (NB cell 6 は MANIFEST_p026 の残りを照合する)
    cnt = {}
    for mf in ('MANIFEST_p026.json', 'MANIFEST_p071.json'):
        m = json.load(open(SRC / mf))
        assert all(r in m['files'] for r in REMOVED), (mf, [r for r in REMOVED if r not in m['files']])
        m['files'] = {k: v for k, v in m['files'].items() if k not in REMOVED}
        m['p104_note'] = NOTE
        if not a.provenance_only:
            json.dump(m, open(OUT / mf, 'w'), indent=1)
        cnt[mf] = len(m['files'])
    if not a.no_provenance:
        assert PROV.is_file() and PROV.stat().st_size > 1000, ('PROVENANCE.md が無い (experiments/evidence/p104-s2/PROVENANCE.md を先に)', PROV)
        shutil.copyfile(PROV, OUT / 'PROVENANCE.md')
    # この Dataset の MANIFEST.json を新しい木で
    new = sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p.relative_to(OUT).as_posix() not in ('MANIFEST.json', 'dataset-metadata.json'))
    assert not [f for f in new if '__pycache__' in f]
    with ThreadPoolExecutor(8) as ex:
        hs = dict(zip(new, ex.map(lambda f: sha(OUT / f), new)))
    for f in new:  # hardlink した file は元と同じバイト列 (sha の一致で写しの壊れを見る)
        if f in man0['sha256'] and f not in REWRITE:
            assert hs[f] == man0['sha256'][f], ('写しの sha256 が元と違う', f)
    base_rel = 'processed/kaggle_assets/casmi26-p103-assets/'
    src = {f: man0['source'].get(f, base_rel + f + ' (unchanged, hardlink of the version-1 file)') for f in new}
    for f in REWRITE:
        if f in src:
            src[f] = 'PROP-104 c1027-C rewrite (scripts/p104_c_assets.py)'
    man = dict(dataset=man0['dataset'], prop='PROP-104 c1027-C (delta-prime with 9 unused third-party weight files removed, provenance table added)',
               base_version_manifest_sha=sha(SRC / 'MANIFEST.json'), removed=list(REMOVED), sha256=hs, source=src,
               same_bytes_as_third_party=man0['same_bytes_as_third_party'])
    json.dump(man, open(OUT / 'MANIFEST.json', 'w'), indent=1)
    dm = json.load(open(SRC / 'dataset-metadata.json'))
    assert dm['id'] == 'kanekotakafumi/casmi26-p103-assets', dm
    _t = (' Version 2 (PROP-104 c1027-C): unused third-party weights removed; PROVENANCE.md lists '
                                             'source database versions / download dates and the code that builds each intermediate file.')
    if _t not in dm['description']:   # 2 回目 (--provenance-only) で重ねない
        dm['description'] += _t
    (OUT / 'dataset-metadata.json').unlink(missing_ok=True)   # hardlink を切ってから書く (元の版の file を書き換えない)
    json.dump(dm, open(OUT / 'dataset-metadata.json', 'w'), indent=1)
    left = [r for r in REMOVED if (OUT / r).exists()]
    assert not left, left
    # 名前でも sha でも残っていない (同じ中身の別名も無い: v3 の fpnet_0/1 と v4b の fpnet_0 は fe_A・fe_B と同じ中身)
    rm_sha = {man0['sha256'][r] for r in REMOVED}
    dup = [f for f, h in hs.items() if h in rm_sha]
    assert not dup, ('外した重みと同じバイト列が残っている', dup)
    tot = sum((OUT / f).stat().st_size for f in new)
    res = dict(out=str(OUT), n_files_src=len(files), n_files_new=len(new) + 2, n_hardlinked=n_link, removed=list(REMOVED),
               removed_bytes=sum((SRC / r).stat().st_size for r in REMOVED), bytes_new=tot, manifest_counts=cnt,
               v4b_manifest_files=len(v4['files']), v4b_manifest_sha=hs['casmi26-v4b-models/MANIFEST.json'],
               manifest_p026_sha=hs['MANIFEST_p026.json'], provenance=('PROVENANCE.md' in hs),
               manifest_sha=sha(OUT / 'MANIFEST.json'))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'assets_c.json', 'w'), indent=1, ensure_ascii=False)
    print('[p104 c assets]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
