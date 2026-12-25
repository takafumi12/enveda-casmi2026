"""PROP-026 段 2 手順 1 (R3): b420 が開くファイルを版つきで private Dataset 用の dir に固める (hard link、追加の disk なし)。

- 中身 = experiments/evidence/p026-s1/assets_sha256.json に載ったファイル (段 1 で sha256 を取った版) + PyPI と sha256 照合済みの
  rdkit 2025.3.6 cp313 wheel (b420 の空文字 source の代わり)
- 元の Dataset の slug を subdir 名に残す (NB の find が 'casmi26-v4b-models/**' のように slug を path に要求する)
- metric/rdkit-2026-3-3-wheel は入れない: 作者の commit log では主プロセスに 2025.3.6 が入った (glob の並び)。2 つの cp313 wheel が
  並ぶと whl[0] が mount 順で決まるので、作者と同じ 2025.3.6 だけを置いて決定的にする (NB の健全性 assert で版を確かめる)
- 各ファイルの sha256 を作り直さずに assets_sha256.json と hard link 元の inode・サイズで照合し、MANIFEST_p026.json を書く
出力: data/processed/kaggle_assets/casmi26-p026-b420-assets/ と casmi26-p026-pctier/ (pubchem-tier は 7.2 GB なので別 Dataset、平置き)
usage: .venv/bin/python scripts/p026_build_assets.py
"""
import hashlib, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, 'experiments/evidence/p026-s1')
OUT = os.path.join(ROOT, 'data/processed/kaggle_assets')
RDKIT_WHL = 'data/external/pub420/ds/rdkit-2025-3-6-cp313/rdkit-2025.3.6-cp313-cp313-manylinux_2_28_x86_64.whl'
RDKIT_SHA = '8bb52f5fc9f1a93817264dffc0ac8b20cea71091f9b8a253ebd288aeae26032f'   # PyPI 公開値 = 作者の direct_url.json
SKIP = {'metric/rdkit-2026-3-3-wheel'}
SPLIT = {'ahmedberatozer/casmi26-pubchem-tier': 'casmi26-p026-pctier'}   # 平置き版 (旧 casmi26-p026-pubchem-tier/ は subdir 版で未使用)
MAIN = 'casmi26-p026-b420-assets'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        assert os.path.samefile(src, dst), ('既存の別ファイル', dst)
        return
    os.link(src, dst)


def main():
    A = json.load(open(os.path.join(EV, 'assets_sha256.json')))
    man = {}
    for ref, r in A.items():
        if ref in SKIP:
            continue
        ds = SPLIT.get(ref, MAIN); slug = ref.split('/')[1]
        for name, f in r['files'].items():
            assert f['size_match'] and f['sha256'], (ref, name)
            src = os.path.join(ROOT, f['local'])
            assert os.path.getsize(src) == f['bytes'], (ref, name)
            rel = name if ref in SPLIT else f'{slug}/{name}'   # 別 Dataset は平置き (NB は basename で探す。zip の一時ファイルを作らない)
            link(src, os.path.join(OUT, ds, rel))
            man.setdefault(ds, {})[rel] = dict(source=f'{ref} v{r["version"]}', sha256=f['sha256'], bytes=f['bytes'])
    w = os.path.join(ROOT, RDKIT_WHL)
    h = sha(w)
    assert h == RDKIT_SHA, ('rdkit wheel の sha256 が PyPI と違う', h)
    rel = 'casmi26-rdkit-2025-3-6-cp313/' + os.path.basename(w)
    link(w, os.path.join(OUT, MAIN, rel))
    man[MAIN][rel] = dict(source='PyPI rdkit 2025.3.6 (BSD-3、b420 の空文字 source の代わり)', sha256=h, bytes=os.path.getsize(w))
    for ds, files in man.items():
        d = os.path.join(OUT, ds)
        json.dump(dict(dataset=f'kanekotakafumi/{ds}', prop='PROP-026', files=files), open(os.path.join(d, 'MANIFEST_p026.json'), 'w'),
                  indent=1, ensure_ascii=False)
        json.dump(dict(title=ds, id=f'kanekotakafumi/{ds}', licenses=[dict(name='other')]),
                  open(os.path.join(d, 'dataset-metadata.json'), 'w'), indent=1)
        # 置き場に余計なファイルが無いこと
        found = set()
        for dp, _, fns in os.walk(d):
            for fn in fns:
                found.add(os.path.relpath(os.path.join(dp, fn), d))
        extra = found - set(files) - {'MANIFEST_p026.json', 'dataset-metadata.json'}
        assert not extra, extra
        print(ds, 'files', len(files), 'GB', round(sum(v['bytes'] for v in files.values()) / 1e9, 2))


if __name__ == '__main__':
    main()
